"""Shared configuration for the long-horizon (cache-length vs. future-token) study.

Experiment question
-------------------
At generation step t the model's last-layer hidden state h_t is, by construction,
the thing that predicts token t+1 (via lm_head). Does h_t *also* encode tokens
t+2 ... t+K ("pre-understanding the future"), and does that ability decay as the
KV-cache / prompt length grows (2k -> 128k)?

We answer it with per-horizon linear *probes* (one lm_head-shaped readout per
horizon k) and an absolute-position-controlled evaluation: the same held-out
passage P is decoded after fillers of increasing length, so only P's absolute
position (cache length) changes, not its content.
"""
from __future__ import annotations

import os

MODEL_ID = "Qwen/Qwen3-8B"

# Horizons. k=1 is read off with the model's own lm_head (exact, no training).
# k=2..5 are the trained probe heads.
HORIZONS = [1, 2, 3, 4, 5]
TRAIN_HORIZONS = [2, 3, 4, 5]

# Cache lengths (total sequence length at which we place the eval passage P).
# 2k/4k = "short", 32k/64k/128k = "long". 64k/128k require YaRN + a big GPU.
CACHE_LENGTHS = [2048, 4096, 32768, 65536, 131072]

# Length of the held-out passage whose future tokens we try to recover.
PASSAGE_LEN = 512

# ---- probe training ----
TRAIN_DATASET = "HuggingFaceFW/fineweb-edu"
TRAIN_DATASET_CONFIG = "sample-10BT"
TRAIN_SEQ_LEN = 1024            # probes are trained on *short* (trustworthy) context
TRAIN_TOKENS = 1_000_000        # number of token-positions to train on (~1M is enough)
TRAIN_BATCH_SIZE = 2
LEARNING_RATE = 5e-4
WARMUP_FRAC = 0.03

# ---- evaluation ----
# Eval passages come from a *different* corpus (wikitext test) to keep the probe's
# targets cleanly held out from the fineweb training distribution.
EVAL_DATASET = "wikitext"
EVAL_DATASET_CONFIG = "wikitext-103-raw-v1"
EVAL_SPLIT = "test"
NUM_EVAL_PASSAGES = 40

# Acceptance / coverage metric: is the true future token among the head's top-n?
# top-1 is exact-match; top-5/10 is how a speculative drafter would actually use it.
TOPN = [1, 5, 10]

# YaRN long-context scaling. Qwen3-8B is native ~32k; to reach 128k we enable YaRN.
# We keep the SAME rope config for *every* cache length so the only thing that
# varies across conditions is absolute position (not the positional encoding).
ENABLE_YARN = True
YARN_ORIGINAL_MAX = 32768
YARN_TARGET_MAX = 131072

# ---- paths ----
ROOT = os.path.dirname(os.path.abspath(__file__))
PROBE_DIR = os.path.join(ROOT, "probes")
RESULTS_DIR = os.path.join(ROOT, "results")
PROBE_PATH = os.path.join(PROBE_DIR, "probe_qwen3_8b.pt")
RESULTS_JSON = os.path.join(RESULTS_DIR, "cache_length_results.json")
RESULTS_CSV = os.path.join(RESULTS_DIR, "cache_length_results.csv")

# ---- content-rich / distractor variant ----
# Fixed natural window placed immediately before P (identical across all
# conditions) so that only the FAR filler content + length vary.
LOCAL_WINDOW = 128
# Far-context content types (spectrum unrelated -> same-genre -> redundant):
#   irrelevant : fineweb-edu, different topic/register (= the position baseline)
#   topical    : other wikitext articles (same corpus/genre as P) -> semantic distractors
#   repeated   : one passage tiled to length -> maximal redundancy / interference
FILLER_TYPES = ["irrelevant", "topical", "repeated"]
RESULTS_DISTRACTOR_DIR = os.path.join(ROOT, "results_distractor")
RESULTS_DISTRACTOR_JSON = os.path.join(RESULTS_DISTRACTOR_DIR, "distractor_results.json")
RESULTS_DISTRACTOR_CSV = os.path.join(RESULTS_DISTRACTOR_DIR, "distractor_results.csv")
