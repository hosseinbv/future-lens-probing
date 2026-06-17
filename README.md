# Future-Lens Probing

**Does an LLM's hidden state already "know" the next few tokens — and does a long prompt erode that foresight?**

At decoding step *t*, a transformer's last-layer hidden state `h_t` is, by construction, the thing that predicts token *t+1* (via `lm_head`). This project asks whether `h_t` *also* encodes tokens *t+2 … t+K* ("pre-understanding the future"), and whether that ability decays as the prompt / KV-cache grows from 2k to 128k tokens. The model studied here is **Qwen3-8B**.

We measure it not with vector similarity but with **future-lens probes**: small `lm_head`-shaped linear readouts, one per horizon *k*, that decode the realized future token directly from `h_t`.

---

## Idea

```
input : h_t                         last-layer hidden state at position t   (dim 4096)
head  : W_k   (4096 × vocab)        one linear readout per horizon k, warm-started from lm_head
output: distribution over vocab     a guess for the token k steps ahead, y_{t+k}
metric: top-n coverage              is the true y_{t+k} among the head's top-n predictions?
```

- **`k=1` needs no training** — the model's own `lm_head` *is* `W_1` (exact logit lens).
- **`k=2…5`** are linear heads, initialized from `lm_head` (this warm-start cuts the data needed ~10×) and trained on a frozen base model.
- **Coverage** (top-1 / top-5 / top-10) is the acceptance-style metric a speculative-decoding drafter actually cares about: is the future token in the head's shortlist?

### Why a probe, not cosine similarity

`cos(h_t, h_{t+k})` compares two internal vectors and never looks at the actual future *token* — high similarity mostly means "the topic didn't change," not "the model anticipated the next tokens." A probe is the only thing that reads a *token* out of a hidden state, so it directly tests decodability of the future.

### Position-controlled evaluation

To isolate **cache length / absolute position** from content, the *same* held-out passage `P` is decoded after fillers of increasing length:

```
input = [ filler suffix of length L-|P| ] + [ passage P ]
```

We take the **suffix** of one fixed filler document, so the tokens immediately before `P` are identical across all `L` — only `P`'s absolute position (and hence cache length) changes.

The **distractor variant** (`eval_distractor.py`) additionally varies the *content type* of the far context (irrelevant / topical / repeated) while holding a fixed local window before `P`, to test whether relevant or distracting long context — not just position — changes lookahead.

---

## Installation

Requires an NVIDIA GPU. 128k-token forwards of an 8B model need ~80 GB (H100) and `flash-attn`; experiments up to 32k run comfortably on 40–48 GB.

```bash
git clone git@github.com:hosseinbv/future-lens-probing.git
cd future-lens-probing
pip install -r requirements.txt
# optional but recommended for 32k+ context:
pip install flash-attn --no-build-isolation
```

Qwen3 needs `transformers >= 4.51`.

---

## Running

```bash
# 1) train the k=2..5 probe heads (~10M tokens, streamed; ~1-2 h on one GPU)
python train_probes.py --train-tokens 10000000 --batch-size 4

# 2) future-token coverage vs cache length, top-1/5/10 (writes results/)
python eval_cache_length.py

# 3) plot
python plot_results.py

# distractor / content-rich variant (writes results_distractor/)
python eval_distractor.py
python plot_distractor.py
```

Quick smoke test on a smaller GPU (skip 64k/128k):

```bash
python eval_cache_length.py --cache-lengths 2048 4096 32768 --num-passages 10
```

All knobs (model, horizons, cache lengths, datasets, paths) live in `config.py`.

**Datasets (Hugging Face Hub):** probes train on streamed `HuggingFaceFW/fineweb-edu`; eval passages come from `wikitext-103` test — a different corpus, so the probe's targets are cleanly held out.

> **Troubleshooting — `CUBLAS_STATUS_INVALID_VALUE`:** if fp16/bf16 matmuls fail while fp32 works, your environment is loading a mismatched system `libcublasLt` over PyTorch's bundled cuBLAS. Run via the `./run.sh` wrapper (it sets `LD_LIBRARY_PATH=""`) so torch uses its own libraries.

---

## Conclusion (main finding)

**Qwen3-8B's hidden state carries substantial multi-token lookahead, and that ability is set by *horizon distance*, not by cache length.**

**1. The hidden state "pre-knows" several future tokens.** Under the acceptance-style top-10 metric, the true future token is in the head's shortlist far above chance (random top-10 over a 152k vocab ≈ 7×10⁻⁵):

| horizon k | top-1 | top-5 | top-10 |
|---|---|---|---|
| 1 (next token) | 0.50 | 0.74 | 0.81 |
| 2 | 0.155 | 0.32 | **0.41** |
| 3 | 0.079 | 0.20 | 0.29 |
| 4 | 0.053 | 0.16 | 0.25 |
| 5 | 0.040 | 0.15 | **0.23** |

Coverage falls sharply from k=1, then decays slowly and plateaus well above chance — the foresight is real out to at least 5 tokens (and much larger than top-1 alone suggests).

**2. Cache length does not erode it.** Across a 64× range (2k → 128k), the k≥2 curves are flat to three decimals, for top-1, top-5 *and* top-10. The five cache-length lines lie on top of each other.

**3. Content type doesn't either.** Filling the cache with irrelevant, topical (same-genre), or repeated/redundant context leaves multi-token lookahead unchanged.

**4. The only length-sensitive quantity is the immediate next token (k=1)** — it drifts ~1–2 points with *irrelevant* long context (generic "context rot"), an effect that relevant context cancels and that never propagates to the k≥2 horizons.

So the original hypothesis — *longer cache degrades pre-understanding of the future* — is **not supported** in any configuration tested. The lookahead budget is governed by how far ahead you look, not by how long the prompt is.

*Caveats:* one model (Qwen3-8B); a chunk of the high-k coverage reflects predictable high-frequency tokens (a unigram-prior floor) rather than purely semantic foresight; YaRN is enabled for all lengths so positional encoding is held constant while only position varies.

---

## Files

| file | role |
|---|---|
| `config.py` | all knobs — model, horizons, cache lengths, datasets, metric, paths |
| `model_utils.py` | model loading (+YaRN) and the `MultiHorizonProbe` |
| `data.py` | streaming train tokens, fixed filler, held-out eval passages, distractor pools |
| `train_probes.py` | train `W_2..W_5`, warm-started from `lm_head` |
| `eval_cache_length.py` | position-controlled coverage vs cache length (top-1/5/10) |
| `eval_distractor.py` | content-rich / distractor variant |
| `plot_results.py`, `plot_distractor.py` | figures |
| `run.sh` | wrapper that fixes the cuBLAS env mismatch |

Trained probe weights (~10 GB) are not committed — regenerate with `train_probes.py`.

> Note: `results_distractor/` artifacts were generated with an earlier top-1-only metric; re-run `eval_distractor.py` to refresh them under the current top-1/5/10 metric.
