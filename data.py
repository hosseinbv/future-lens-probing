"""Dataset helpers: a streaming token iterator for probe training, and helpers to
build the long filler + held-out eval passages."""
from __future__ import annotations

from typing import Iterator, List

import torch
from datasets import load_dataset

import config as C


def stream_token_batches(tokenizer, seq_len: int, batch_size: int,
                         total_tokens: int) -> Iterator[torch.Tensor]:
    """Yield [batch_size, seq_len] LongTensors of contiguous tokens from fineweb-edu.

    Stops once ~total_tokens positions have been emitted.
    """
    ds = load_dataset(C.TRAIN_DATASET, name=C.TRAIN_DATASET_CONFIG,
                      split="train", streaming=True)
    buf: List[int] = []
    emitted = 0
    seqs: List[List[int]] = []
    for ex in ds:
        ids = tokenizer(ex["text"], add_special_tokens=False)["input_ids"]
        buf.extend(ids)
        while len(buf) >= seq_len:
            seqs.append(buf[:seq_len])
            buf = buf[seq_len:]
            if len(seqs) == batch_size:
                yield torch.tensor(seqs, dtype=torch.long)
                emitted += batch_size * seq_len
                seqs = []
                if emitted >= total_tokens:
                    return


def collect_long_filler(tokenizer, min_len: int) -> torch.Tensor:
    """A single fixed filler document of >= min_len tokens (from fineweb-edu)."""
    ds = load_dataset(C.TRAIN_DATASET, name=C.TRAIN_DATASET_CONFIG,
                      split="train", streaming=True)
    buf: List[int] = []
    for ex in ds:
        buf.extend(tokenizer(ex["text"], add_special_tokens=False)["input_ids"])
        if len(buf) >= min_len:
            break
    return torch.tensor(buf[:min_len], dtype=torch.long)


def collect_eval_passages(tokenizer, passage_len: int, n: int) -> List[torch.Tensor]:
    """`n` held-out passages of `passage_len` tokens each from wikitext-103 test."""
    ds = load_dataset(C.EVAL_DATASET, C.EVAL_DATASET_CONFIG, split=C.EVAL_SPLIT)
    buf: List[int] = []
    passages: List[torch.Tensor] = []
    for text in ds["text"]:
        if not text.strip():
            continue
        buf.extend(tokenizer(text, add_special_tokens=False)["input_ids"])
        while len(buf) >= passage_len:
            passages.append(torch.tensor(buf[:passage_len], dtype=torch.long))
            buf = buf[passage_len:]
            if len(passages) == n:
                return passages
    return passages


def _accumulate_tokens(tokenizer, texts, min_len: int) -> list:
    buf: list = []
    for t in texts:
        if not t or not t.strip():
            continue
        buf.extend(tokenizer(t, add_special_tokens=False)["input_ids"])
        if len(buf) >= min_len:
            break
    return buf


def collect_filler_pool(tokenizer, ftype: str, min_len: int) -> torch.Tensor:
    """A fixed far-context pool of >= min_len tokens of the requested content type.

    irrelevant : fineweb-edu (different topic/register than the wikitext targets)
    topical    : wikitext-103 *train* articles (same genre as the test passages)
    repeated   : a single ~512-tok passage tiled to length (redundancy/interference)
    """
    if ftype == "irrelevant":
        return collect_long_filler(tokenizer, min_len)
    if ftype == "topical":
        ds = load_dataset(C.EVAL_DATASET, C.EVAL_DATASET_CONFIG,
                          split="train", streaming=True)
        buf = _accumulate_tokens(tokenizer, (ex["text"] for ex in ds), min_len)
        return torch.tensor(buf[:min_len], dtype=torch.long)
    if ftype == "repeated":
        ds = load_dataset(C.EVAL_DATASET, C.EVAL_DATASET_CONFIG,
                          split="train", streaming=True)
        seed = _accumulate_tokens(tokenizer, (ex["text"] for ex in ds), 512)[:512]
        reps = min_len // len(seed) + 1
        return torch.tensor((seed * reps)[:min_len], dtype=torch.long)
    raise ValueError(f"unknown filler type {ftype}")
