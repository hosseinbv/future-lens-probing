"""Plot future-token coverage vs. cache length, for top-1/5/10.

One panel per top-n metric: coverage (true token in head's top-n) vs horizon k,
one line per cache length L. A speculative drafter accepts a token if it's in the
top-n, so top-5/10 is the operationally relevant view; top-1 is the strict version.

The question is whether the lines for different L separate (long context decays
faster). If they stay stacked together at top-5/10 too, cache length has no effect
on lookahead even under the lenient acceptance metric.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt

import config as C


def main():
    with open(C.RESULTS_JSON) as f:
        res = json.load(f)

    Ls = sorted(int(L) for L in res)
    ks = sorted(int(k) for k in res[str(Ls[0])])
    metrics = [f"top{n}" for n in C.TOPN]

    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4.5))
    if len(metrics) == 1:
        axes = [axes]
    for ax, m in zip(axes, metrics):
        for L in Ls:
            y = [res[str(L)][str(k)][m] for k in ks]
            ax.plot(ks, y, marker="o", label=f"L={L}")
        ax.set(title=f"{m} coverage", xlabel="horizon k", ylabel=f"{m} accuracy")
        ax.set_xticks(ks)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("Future-token coverage vs cache length (pure position)")
    fig.tight_layout()
    out = f"{C.RESULTS_DIR}/cache_length_curves.png"
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
