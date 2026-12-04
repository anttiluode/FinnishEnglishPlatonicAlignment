"""Model loading and architecture-agnostic access to the residual stream.

Everything the J-lens needs from a causal LM:
  * the list of transformer blocks (we hook their *inputs* = residual stream),
  * the final normalization module (its *input* is h_L, the pre-norm final state),
  * the effective readout u_t = P (g * w_t)  (paper Eq. S2: final-norm gain folded
    into the unembedding row, plus mean subtraction for LayerNorm).
"""
from __future__ import annotations

import torch
import torch.nn as nn


def load_model(name: str, device: str = "cuda", dtype: torch.dtype = torch.bfloat16):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    try:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    except TypeError:  # older transformers
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def find_parts(model: nn.Module):
    """Return (blocks: nn.ModuleList, final_norm: nn.Module)."""
    candidates = [
        ("transformer", "h", "ln_f"),          # GPT-2, BLOOM
        ("gpt_neox", "layers", "final_layer_norm"),  # Pythia
        ("model", "layers", "norm"),           # Llama / Qwen / OLMo / Gemma
        ("transformer", "layers", "ln_f"),
    ]
    for root, blocks_name, norm_name in candidates:
        r = getattr(model, root, None)
        if r is None:
            continue
        blocks = getattr(r, blocks_name, None)
        norm = getattr(r, norm_name, None)
        if isinstance(blocks, nn.ModuleList) and norm is not None:
            return blocks, norm
    raise RuntimeError(f"Don't know where the blocks/final norm live in {type(model).__name__}")


def is_layernorm(norm: nn.Module) -> bool:
    """LayerNorm subtracts the mean (projector P); RMSNorm does not."""
    if isinstance(norm, nn.LayerNorm):
        return True
    name = type(norm).__name__.lower()
    return "layernorm" in name and "rms" not in name


def layer_index(n_blocks: int, frac: float) -> int:
    """Block whose *input* we read at relative depth `frac` (0 = first block)."""
    return int(round(frac * (n_blocks - 1)))


@torch.no_grad()
def folded_readout(model: nn.Module, norm: nn.Module, token_ids) -> torch.Tensor:
    """u_t = P (g * w_t) for each token id (float32, [n, d])."""
    W = model.get_output_embeddings().weight  # [V, d]
    ids = torch.as_tensor(token_ids, device=W.device, dtype=torch.long)
    w = W[ids].float()
    g = getattr(norm, "weight", None)
    if g is not None:
        g = g.float()
        # Gemma-style RMSNorm stores (gain - 1); handled by name.
        if "gemma" in type(norm).__name__.lower():
            g = g + 1.0
        w = w * g
    if is_layernorm(norm):
        w = w - w.mean(dim=-1, keepdim=True)
    return w.cpu()


# ---------------------------------------------------------------- hooks
def _get_hs(args, kwargs):
    if len(args) > 0:
        return args[0], True
    return kwargs["hidden_states"], False


def _set_hs(args, kwargs, new, positional):
    if positional:
        return (new,) + tuple(args[1:]), kwargs
    kwargs = dict(kwargs)
    kwargs["hidden_states"] = new
    return args, kwargs


class StopForward(Exception):
    """Raised from the final-norm hook to skip the norm + lm_head (saves memory)."""


def hidden_size(model) -> int:
    return model.get_output_embeddings().weight.shape[1]
