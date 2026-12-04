"""Finite-difference check of the J-lens (paper Eq. S3), float64, on a tiny model.

Adding the same small delta at every position of layer l should change
sum_{p'} u . h_{L,p'} by  T * (M u) . delta  to first order.

    python tests/test_jacobian.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fepa import arch, jlens  # noqa: E402


def check(model, layers, T=24):
    model = model.double().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    torch.manual_seed(0)
    V = model.get_output_embeddings().weight.shape[0]
    x = torch.randint(0, V, (1, T))
    L = jlens.compute_lens(model, x, layers, chunk=8, device="cpu", log_every=0)
    blocks, norm = arch.find_parts(model)
    d = arch.hidden_size(model)
    worst = 0.0
    for k in layers:
        M = L[k]["M"].double()
        for trial in range(3):
            u = torch.randn(d, dtype=torch.float64)
            delta = torch.randn(d, dtype=torch.float64) * 1e-5
            pred = T * (M @ u) @ delta

            def readout(add):
                st = {}

                def pre(mod, args, kwargs):
                    hs, pos = arch._get_hs(args, kwargs)
                    return arch._set_hs(args, kwargs, hs + add, pos)

                def npre(mod, args, kwargs):
                    st["L"] = args[0] if args else next(iter(kwargs.values()))

                h1 = blocks[k].register_forward_pre_hook(pre, with_kwargs=True)
                h2 = norm.register_forward_pre_hook(npre, with_kwargs=True)
                with torch.no_grad():
                    model(input_ids=x, use_cache=False)
                h1.remove(); h2.remove()
                return (st["L"][0] @ u).sum()

            fd = (readout(delta) - readout(-delta)) / 2
            rel = abs(float(fd - pred)) / max(abs(float(fd)), 1e-30)
            worst = max(worst, rel)
            print(f"  layer {k} trial {trial}: finite-diff {float(fd):+.6e}  J-lens {float(pred):+.6e}  rel.err {rel:.1e}")
    return worst


def main():
    from transformers import GPT2Config, GPT2LMHeadModel, GPTNeoXConfig, GPTNeoXForCausalLM
    torch.manual_seed(0)
    g = GPT2LMHeadModel(GPT2Config(vocab_size=97, n_embd=32, n_layer=4, n_head=4, n_positions=64))
    n = GPTNeoXForCausalLM(GPTNeoXConfig(vocab_size=97, hidden_size=32, num_hidden_layers=4,
                                         num_attention_heads=4, intermediate_size=64,
                                         max_position_embeddings=64))
    w = 0.0
    for name, m in [("gpt2", g), ("gpt_neox", n)]:
        print(name)
        w = max(w, check(m, [1, 3]))
    print(f"worst relative error {w:.1e}")
    assert w < 1e-4, "J-lens disagrees with finite differences"
    print("OK")


if __name__ == "__main__":
    main()
