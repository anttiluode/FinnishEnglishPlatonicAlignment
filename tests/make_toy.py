"""Build a toy two-language world for testing the pipeline offline (CPU, ~minutes).

Two made-up languages share 160 concepts in 16 topics; each language has its own
random spelling for every concept, plus 30 words that exist only in that
language. A tiny GPT-2 is trained on 'English', a tiny GPT-NeoX on 'Finnish'
(different architectures, different seeds, no shared text). This only checks
that the code runs and that a real shared structure shows up as signal; it says
nothing about real models.

    python tests/make_toy.py toy        -> toy/{en,fi}_model, toy/{en,fi}.txt, toy/dict.txt
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import torch

N_TOPICS, PER_TOPIC, N_ONLY = 16, 10, 30


def word(rng, letters, used):
    while True:
        w = "".join(rng.choice(letters) for _ in range(rng.randint(4, 7)))
        if w not in used:
            used.add(w)
            return w


def secondary(c):
    """Each concept has its own second topic -> every word gets a unique fingerprint."""
    t, j = divmod(c, PER_TOPIC)
    return (t + 1 + (j * 5) % (N_TOPICS - 1)) % N_TOPICS


def corpus(rng, words, n_sent, only):
    lines = []
    zipf = [1.0 / (j + 1) for j in range(PER_TOPIC)]  # word frequency differs inside a topic

    def draw(t):
        return t * PER_TOPIC + rng.choices(range(PER_TOPIC), weights=zipf)[0]

    for _ in range(n_sent):
        head = draw(rng.randrange(N_TOPICS))
        t, s = head // PER_TOPIC, secondary(head)
        toks = [words[head]]
        for _ in range(rng.randint(8, 16)):
            r = rng.random()
            c = draw(t) if r < 0.55 else draw(s) if r < 0.85 else head if r < 0.93 else rng.randrange(N_TOPICS * PER_TOPIC)
            toks.append(words[c])
        if rng.random() < 0.3:
            toks.insert(rng.randrange(len(toks)), rng.choice(only))
        lines.append(" ".join(toks) + " .")
    return "\n".join(lines)


def tokenizer(text, path):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=3000, special_tokens=["<eos>"],
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tk.train_from_iterator(text.splitlines(), tr)
    t = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<eos>")
    t.save_pretrained(path)
    return t


def train(model, tok, text, steps, seed, T=64, B=16):
    torch.manual_seed(seed)
    ids = torch.tensor(tok.encode(text, add_special_tokens=False))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    model.train()
    for s in range(steps):
        st = torch.randint(0, len(ids) - T - 1, (B,))
        x = torch.stack([ids[i:i + T] for i in st])
        loss = model(input_ids=x, labels=x).loss
        opt.zero_grad(); loss.backward(); opt.step()
        if s % 300 == 0:
            print(f"    step {s} loss {loss.item():.3f}")
    model.eval()


def main(out="toy", steps=1200):
    from transformers import GPT2Config, GPT2LMHeadModel, GPTNeoXConfig, GPTNeoXForCausalLM
    out = Path(out); out.mkdir(exist_ok=True)
    rng = random.Random(0)
    n = N_TOPICS * PER_TOPIC
    used = set()
    en = [word(rng, "abcdefghiklmnoprstuvw", used) for _ in range(n)]
    fi = [word(rng, "aeiouyäöhjklmnprstv", used) for _ in range(n)]
    en_only = [word(rng, "abcdefghiklmnoprstuvw", used) for _ in range(N_ONLY)]
    fi_only = [word(rng, "aeiouyäöhjklmnprstv", used) for _ in range(N_ONLY)]
    # dictionary: real pairs + one-sided entries whose translation never appears (multi-token)
    d = [f"{e} {f}" for e, f in zip(en, fi)]
    d += [f"{e} zqzqxwxw{''.join(chr(97 + int(c)) for c in str(i))}" for i, e in enumerate(en_only)]
    d += [f"qzqzwxwx{''.join(chr(97 + int(c)) for c in str(i))} {f}" for i, f in enumerate(fi_only)]
    rng.shuffle(d)
    (out / "dict.txt").write_text("\n".join(d), encoding="utf-8")
    ten = corpus(random.Random(1), en, 6000, en_only)
    tfi = corpus(random.Random(2), fi, 6000, fi_only)
    (out / "en.txt").write_text(ten, encoding="utf-8")
    (out / "fi.txt").write_text(tfi, encoding="utf-8")
    for side, text, seed in [("en", ten, 1), ("fi", tfi, 2)]:
        print(f"  training toy {side} model")
        tok = tokenizer(text, out / f"{side}_model")
        torch.manual_seed(seed)
        if side == "en":
            m = GPT2LMHeadModel(GPT2Config(vocab_size=len(tok), n_embd=64, n_layer=4, n_head=4, n_positions=128))
        else:
            m = GPTNeoXForCausalLM(GPTNeoXConfig(vocab_size=len(tok), hidden_size=64, num_hidden_layers=4,
                                                 num_attention_heads=4, intermediate_size=256,
                                                 max_position_embeddings=128))
        train(m, tok, text, steps, seed)
        m.save_pretrained(out / f"{side}_model")


if __name__ == "__main__":
    main(*(sys.argv[1:2] or ["toy"]))
