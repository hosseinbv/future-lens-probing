"""Train multi-horizon linear probes for Qwen3-8B.

For each token position t we collect the post-final-norm hidden state h_t and the
realized future tokens y_{t+k}. A linear head W_k (warm-started from lm_head) is
trained to map h_t -> y_{t+k}. The base model is frozen; only the heads train.
Hidden states are streamed and never stored to disk.

Usage:
    python train_probes.py                       # defaults from config.py
    python train_probes.py --train-tokens 2000000
"""
from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F
from transformers import get_cosine_schedule_with_warmup

import config as C
from data import stream_token_batches
from model_utils import MultiHorizonProbe, hidden_states, load_model_and_tokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-tokens", type=int, default=C.TRAIN_TOKENS)
    ap.add_argument("--seq-len", type=int, default=C.TRAIN_SEQ_LEN)
    ap.add_argument("--batch-size", type=int, default=C.TRAIN_BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=C.LEARNING_RATE)
    ap.add_argument("--horizons", type=int, nargs="+", default=C.TRAIN_HORIZONS)
    ap.add_argument("--out", default=C.PROBE_PATH)
    args = ap.parse_args()

    device = "cuda"
    model, tok = load_model_and_tokenizer()
    hidden = model.config.hidden_size
    vocab = model.config.vocab_size
    maxk = max(args.horizons)

    lm_head_w = model.get_output_embeddings().weight.detach().float()  # [vocab, hidden]
    probe = MultiHorizonProbe(hidden, vocab, args.horizons,
                              init_weight=lm_head_w).to(device, torch.float32)
    del lm_head_w

    opt = torch.optim.AdamW(probe.parameters(), lr=args.lr, weight_decay=0.0)
    total_steps = max(1, args.train_tokens // (args.batch_size * args.seq_len))
    sched = get_cosine_schedule_with_warmup(
        opt, int(C.WARMUP_FRAC * total_steps), total_steps)

    print(f"Training heads {args.horizons} | ~{total_steps} steps "
          f"| {args.train_tokens} tokens")
    step = 0
    run_loss = 0.0
    for batch in stream_token_batches(tok, args.seq_len, args.batch_size,
                                      args.train_tokens):
        ids = batch.to(device)                              # [B, T]
        h = hidden_states(model, ids).float()               # [B, T, hidden]

        loss = 0.0
        for k in args.horizons:
            # h_t predicts token t+k:  inputs h[:, :T-k], targets ids[:, k:]
            logits = probe(h[:, : -k, :], k)                # [B, T-k, vocab]
            tgt = ids[:, k:]                                # [B, T-k]
            loss = loss + F.cross_entropy(
                logits.reshape(-1, vocab), tgt.reshape(-1))
        loss = loss / len(args.horizons)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
        opt.step()
        sched.step()

        run_loss += loss.item()
        step += 1
        if step % 20 == 0:
            print(f"step {step}/{total_steps}  loss {run_loss/20:.4f}  "
                  f"lr {sched.get_last_lr()[0]:.2e}")
            run_loss = 0.0

    probe.save(args.out)
    print(f"Saved probe -> {args.out}")


if __name__ == "__main__":
    main()
