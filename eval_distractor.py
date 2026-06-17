"""Content-rich / distractor variant of the cache-length study.

Same position-controlled spine as eval_cache_length.py, but now the FAR context
content type is varied while the local context of P is held fixed:

    input = [ far filler (TYPE, length L-|P|-W) ] + [ fixed local window (W) ] + [ P ]

The W-token window immediately before P is identical across every condition, so the
only things that change are (a) the cache length L and (b) the *content type* of the
far context. This isolates "does crowding the cache with relevant/distracting content
(beyond pure position) erode lookahead on P?".

Filler types: irrelevant (baseline) | topical (same-genre distractors) | repeated
(redundant/interference). Uses the SAME trained probe across all conditions.

Usage:
    ./run.sh python eval_distractor.py
    ./run.sh python eval_distractor.py --filler-types topical --cache-lengths 2048 32768
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import torch

import config as C
from data import (collect_eval_passages, collect_filler_pool, collect_long_filler)
from eval_cache_length import horizon_metrics
from model_utils import MultiHorizonProbe, hidden_states, load_model_and_tokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--filler-types", nargs="+", default=C.FILLER_TYPES)
    ap.add_argument("--cache-lengths", type=int, nargs="+", default=C.CACHE_LENGTHS)
    ap.add_argument("--num-passages", type=int, default=C.NUM_EVAL_PASSAGES)
    ap.add_argument("--passage-len", type=int, default=C.PASSAGE_LEN)
    ap.add_argument("--local-window", type=int, default=C.LOCAL_WINDOW)
    ap.add_argument("--probe", default=C.PROBE_PATH)
    args = ap.parse_args()
    os.makedirs(C.RESULTS_DISTRACTOR_DIR, exist_ok=True)

    device = "cuda"
    model, tok = load_model_and_tokenizer()
    hidden, vocab = model.config.hidden_size, model.config.vocab_size
    probe = MultiHorizonProbe.load(args.probe, hidden, vocab, device, torch.float32)
    horizons = [1] + probe.horizons

    def readout_for(k):
        return (lambda h: model.lm_head(h)) if k == 1 else (lambda h: probe(h.float(), k))

    W = args.local_window
    max_far = max(args.cache_lengths) - args.passage_len - W
    # Fixed neutral local window, identical for every condition.
    local_win = collect_long_filler(tok, W)[:W]
    passages = collect_eval_passages(tok, args.passage_len, args.num_passages)
    print(f"{len(passages)} eval passages | local window W={W} | "
          f"types={args.filler_types}")

    # results[ftype][L][k] = {"correct": {n: count}, "nll": float, "count": int}
    results = {ft: {L: {k: {"correct": {n: 0 for n in C.TOPN}, "nll": 0.0, "count": 0}
                        for k in horizons}
                    for L in args.cache_lengths} for ft in args.filler_types}

    for ft in args.filler_types:
        pool = collect_filler_pool(tok, ft, max_far)
        print(f"[{ft}] far pool = {pool.numel()} tok")
        for L in args.cache_lengths:
            far_len = L - args.passage_len - W
            far = pool[pool.numel() - far_len:]            # suffix -> fixed boundary
            prefix = torch.cat([far, local_win])           # [L-|P|]
            for P in passages:
                ids = torch.cat([prefix, P]).unsqueeze(0).to(device)
                h = hidden_states(model, ids)[0]
                h_P = h[L - args.passage_len:]             # hidden states over P
                for k in horizons:
                    cdict, nll, cnt = horizon_metrics(h_P, P.to(device), k, readout_for(k))
                    cell = results[ft][L][k]
                    for n in C.TOPN:
                        cell["correct"][n] += cdict[n]
                    cell["nll"] += nll
                    cell["count"] += cnt
                del h, h_P, ids
            cov = {k: "/".join(
                f"{results[ft][L][k]['correct'][n]/max(1,results[ft][L][k]['count']):.3f}"
                for n in C.TOPN) for k in horizons}
            print(f"[{ft}] L={L:>7}  top{'/'.join(map(str,C.TOPN))} by k: {cov}")

    def to_cell(a):
        c = max(1, a["count"])
        d = {f"top{n}": a["correct"][n] / c for n in C.TOPN}
        d["nll"] = a["nll"] / c
        d["n"] = a["count"]
        return d

    out = {ft: {str(L): {str(k): to_cell(results[ft][L][k]) for k in horizons}
                for L in args.cache_lengths} for ft in args.filler_types}
    with open(C.RESULTS_DISTRACTOR_JSON, "w") as f:
        json.dump(out, f, indent=2)
    with open(C.RESULTS_DISTRACTOR_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filler_type", "cache_length", "horizon"]
                   + [f"top{n}" for n in C.TOPN] + ["nll", "n"])
        for ft in args.filler_types:
            for L in args.cache_lengths:
                for k in horizons:
                    r = out[ft][str(L)][str(k)]
                    w.writerow([ft, L, k] + [r[f"top{n}"] for n in C.TOPN]
                               + [r["nll"], r["n"]])
    print(f"Wrote {C.RESULTS_DISTRACTOR_JSON} and {C.RESULTS_DISTRACTOR_CSV}")


if __name__ == "__main__":
    main()
