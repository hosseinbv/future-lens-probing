"""Model loading + the multi-horizon probe."""
from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

import config as C


def load_model_and_tokenizer(enable_yarn: bool = C.ENABLE_YARN,
                             device_map: str = "cuda"):
    """Load Qwen3-8B (bf16) and tokenizer.

    `model.model(input_ids).last_hidden_state` gives the POST-final-norm hidden
    state -- exactly the vector lm_head consumes -- so the k=1 logit-lens is exact
    and probe heads warm-started from lm_head are consistent.
    """
    cfg = AutoConfig.from_pretrained(C.MODEL_ID)
    if enable_yarn:
        factor = C.YARN_TARGET_MAX / C.YARN_ORIGINAL_MAX
        cfg.rope_scaling = {
            "rope_type": "yarn",
            "factor": float(factor),
            "original_max_position_embeddings": C.YARN_ORIGINAL_MAX,
        }
        cfg.max_position_embeddings = max(cfg.max_position_embeddings, C.YARN_TARGET_MAX)

    # Prefer flash-attention-2 for long context; fall back to sdpa.
    attn = "flash_attention_2"
    try:
        model = AutoModelForCausalLM.from_pretrained(
            C.MODEL_ID, config=cfg, dtype=torch.bfloat16,
            attn_implementation=attn, device_map=device_map,
        )
    except Exception:
        attn = "sdpa"
        model = AutoModelForCausalLM.from_pretrained(
            C.MODEL_ID, config=cfg, dtype=torch.bfloat16,
            attn_implementation=attn, device_map=device_map,
        )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    tok = AutoTokenizer.from_pretrained(C.MODEL_ID)
    print(f"Loaded {C.MODEL_ID} | attn={attn} | yarn={enable_yarn} | "
          f"hidden={model.config.hidden_size} vocab={model.config.vocab_size}")
    return model, tok


@torch.no_grad()
def hidden_states(model, input_ids: torch.Tensor) -> torch.Tensor:
    """Post-final-norm last-layer hidden states, shape [B, T, hidden] (bf16)."""
    return model.model(input_ids=input_ids, use_cache=False).last_hidden_state


class MultiHorizonProbe(nn.Module):
    """One linear lm_head-shaped readout per horizon k.

    Input : h_t  (last-layer hidden state at position t)        [*, hidden]
    Output: logits over vocabulary -- a guess for token t+k     [*, vocab]
    """

    def __init__(self, hidden: int, vocab: int, horizons,
                 init_weight: torch.Tensor | None = None):
        super().__init__()
        self.horizons = list(horizons)
        self.heads = nn.ModuleDict()
        for k in self.horizons:
            lin = nn.Linear(hidden, vocab, bias=False)
            if init_weight is not None:                     # warm-start from lm_head
                lin.weight.data.copy_(init_weight.to(lin.weight.dtype))
            self.heads[str(k)] = lin

    def forward(self, h: torch.Tensor, k: int) -> torch.Tensor:
        return self.heads[str(k)](h)

    def save(self, path: str):
        torch.save({"horizons": self.horizons,
                    "state_dict": self.state_dict()}, path)

    @classmethod
    def load(cls, path: str, hidden: int, vocab: int, device="cuda",
             dtype=torch.float32) -> "MultiHorizonProbe":
        blob = torch.load(path, map_location="cpu")
        probe = cls(hidden, vocab, blob["horizons"])
        probe.load_state_dict(blob["state_dict"])
        return probe.to(device=device, dtype=dtype)
