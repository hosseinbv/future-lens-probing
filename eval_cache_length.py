"""Measure future-token decodability vs. cache length (absolute position).

Design (position-controlled):
    input = [ filler suffix of length L-|P| ] + [ held-out passage P ]
The SAME passage P is decoded at every cache length L. We take the *suffix* of one
fixed filler document, so the tokens immediately preceding P are identical across
all L -- only P's absolute position (and therefore the cache length) changes.

For every position t inside P and horizon k we ask: can we recover the (known)
token P[t+k] from h_t?  k=1 uses the model's own lm_head (exact); k>=2 use the
trained probe heads. We report top-1 accuracy and NLL, aggregated over passages.

Usage:
    python eval_cache_length.py
    python eval_cache_length.py --cache-lengths 2048 4096 32768
"""
from __future__ import annotations

import argparse
import csv
import json

import torch
import torch.nn.functional as F

import config as C
from data import collect_eval_passages, collect_long_filler
from model_utils import MultiHorizonProbe, hidden_states, load_model_and_tokenizer


@torch.no_grad()
def horizon_metrics(h_P: torch.Tensor, p_ids: torch.Tensor, k: int, readout,
                    topn=tuple(C.TOPN)):
    """h_P: [|P|, hidden] hidden states over P. readout(h)->logits [*, vocab].
    Returns (topn_correct: {n: count}, sum_nll, count) for horizon k.
    topn_correct[n] = # positions where the true token P[t+k] is in the head's top-n.
    """
    Pn = h_P.shape[0]
    if Pn - k <= 0:
        return {n: 0 for n in topn}, 0.0, 0
    h = h_P[: Pn - k]                       # h_t for t = 0 .. Pn-1-k
    tgt = p_ids[k:Pn]                        # token P[t+k]
    logits = readout(h).float()             # [Pn-k, vocab]
    idx = logits.topk(max(topn), dim=-1).indices          # [N, max(topn)]
    hits = idx == tgt.unsqueeze(1)                         # [N, max(topn)]
    correct = {n: hits[:, :n].any(dim=1).sum().item() for n in topn}
    nll = F.cross_entropy(logits, tgt, reduction="sum").item()
    return correct, nll, tgt.numel()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-lengths", type=int, nargs="+", default=C.CACHE_LENGTHS)
    ap.add_argument("--num-passages", type=int, default=C.NUM_EVAL_PASSAGES)
    ap.add_argument("--passage-len", type=int, default=C.PASSAGE_LEN)
    ap.add_argument("--probe", default=C.PROBE_PATH)
    args = ap.parse_args()

    device = "cuda"
    model, tok = load_model_and_tokenizer()
    hidden, vocab = model.config.hidden_size, model.config.vocab_size

    probe = MultiHorizonProbe.load(args.probe, hidden, vocab, device, torch.float32)
    horizons = [1] + probe.horizons          # k=1 via lm_head, rest via probe

    def readout_for(k):
        if k == 1:
            return lambda h: model.lm_head(h)            # exact next-token lens
        return lambda h: probe(h.float(), k)

    max_L = max(args.cache_lengths)
    filler = collect_long_filler(tok, max_L)             # fixed [>=max_L]
    passages = collect_eval_passages(tok, args.passage_len, args.num_passages)
    print(f"filler={filler.numel()} tok | {len(passages)} eval passages")

    # accumulators[L][k] = {"correct": {n: count}, "nll": float, "count": int}
    acc = {L: {k: {"correct": {n: 0 for n in C.TOPN}, "nll": 0.0, "count": 0}
               for k in horizons} for L in args.cache_lengths}

    for L in args.cache_lengths:
        prefix_len = L - args.passage_len
        prefix = filler[filler.numel() - prefix_len:]    # suffix -> fixed local ctx
        for i, P in enumerate(passages):
            ids = torch.cat([prefix, P]).unsqueeze(0).to(device)   # [1, L]
            h = hidden_states(model, ids)[0]             # [L, hidden]
            h_P = h[prefix_len:]                         # [|P|, hidden]
            for k in horizons:
                cdict, nll, cnt = horizon_metrics(h_P, P.to(device), k, readout_for(k))
                for n in C.TOPN:
                    acc[L][k]["correct"][n] += cdict[n]
                acc[L][k]["nll"] += nll
                acc[L][k]["count"] += cnt
            del h, h_P, ids
        cov = {k: "/".join(f"{acc[L][k]['correct'][n]/max(1,acc[L][k]['count']):.3f}"
                           for n in C.TOPN) for k in horizons}
        print(f"L={L:>7}  top{'/'.join(map(str,C.TOPN))} by k: {cov}")

    # ---- write results ----
    def cell(a):
        c = max(1, a["count"])
        out = {f"top{n}": a["correct"][n] / c for n in C.TOPN}
        out["nll"] = a["nll"] / c
        out["n"] = a["count"]
        return out

    results = {str(L): {str(k): cell(acc[L][k]) for k in horizons}
               for L in args.cache_lengths}
    with open(C.RESULTS_JSON, "w") as f:
        json.dump(results, f, indent=2)
    with open(C.RESULTS_CSV, "w", newline="") as f:
        w = csv.writer(f)
        cols = ["cache_length", "horizon"] + [f"top{n}" for n in C.TOPN] + ["nll", "n"]
        w.writerow(cols)
        for L in args.cache_lengths:
            for k in horizons:
                r = results[str(L)][str(k)]
                w.writerow([L, k] + [r[f"top{n}"] for n in C.TOPN] + [r["nll"], r["n"]])
    print(f"Wrote {C.RESULTS_JSON} and {C.RESULTS_CSV}")


if __name__ == "__main__":
    main()
