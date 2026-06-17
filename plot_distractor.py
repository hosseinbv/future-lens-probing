"""Plot the content/distractor variant: accuracy vs cache length, one line per
filler type, faceted by horizon k.

If a filler type's line droops as L grows (and more steeply than the irrelevant
baseline), then content-rich long context -- not pure position -- is what erodes
the model's lookahead on P.
"""
from __future__ import annotations

import argparse
import json

import matplotlib.pyplot as plt

import config as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default=f"top{max(C.TOPN)}",
                    help="top1 | top5 | top10")
    args = ap.parse_args()
    m = args.metric

    with open(C.RESULTS_DISTRACTOR_JSON) as f:
        res = json.load(f)

    ftypes = list(res)
    Ls = sorted(int(L) for L in res[ftypes[0]])
    ks = sorted(int(k) for k in res[ftypes[0]][str(Ls[0])])

    fig, axes = plt.subplots(1, len(ks), figsize=(4 * len(ks), 4), sharex=True)
    for ax, k in zip(axes, ks):
        for ft in ftypes:
            y = [res[ft][str(L)][str(k)][m] for L in Ls]
            ax.plot(Ls, y, marker="o", label=ft)
        ax.set_xscale("log", base=2)
        ax.set_xticks(Ls)
        ax.set_xticklabels([f"{L//1024}k" for L in Ls], rotation=45)
        ax.set(title=f"horizon k={k}", xlabel="cache length")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(f"{m} accuracy")
    axes[-1].legend()
    fig.suptitle(f"Future-token {m} vs cache length, by far-context content type")
    fig.tight_layout()
    out = f"{C.RESULTS_DISTRACTOR_DIR}/distractor_curves_{m}.png"
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
