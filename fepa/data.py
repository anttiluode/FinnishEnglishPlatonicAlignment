"""Bilingual dictionary, single-token filtering and text passages.

The dictionary is ONLY used for (a) pairing kernels for evaluation, (b) anchors
for the anchored rotation, (c) scoring the zero-anchor GW matching. Neither
model ever sees it.
"""
from __future__ import annotations

import random
import re
import urllib.request
from pathlib import Path

import torch

MUSE_URLS = [
    "https://dl.fbaipublicfiles.com/arrival/dictionaries/en-fi.txt",
    "https://dl.fbaipublicfiles.com/arrival/dictionaries/en-fi.0-5000.txt",
    "https://dl.fbaipublicfiles.com/arrival/dictionaries/en-fi.5000-6500.txt",
]

EN_STOP = set("""
a about above after again against all am an and any are as at be because been before
being below between both but by can did do does doing down during each few for from
further had has have having he her here hers herself him himself his how i if in into
is it its itself just me more most my myself no nor not now of off on once only or other
our ours ourselves out over own same she should so some such than that the their theirs
them themselves then there these they this those through to too under until up very was
we were what when where which while who whom why will with you your yours yourself
yourselves also would could may might must shall one two three
""".split())

_EN_RE = re.compile(r"^[a-z]{3,}$")
_FI_RE = re.compile(r"^[a-zåäö]{3,}$")


def download_dictionary(dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    lines: list[str] = []
    for url in MUSE_URLS:
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                txt = r.read().decode("utf-8", errors="ignore")
            lines.extend(txt.splitlines())
            print(f"  downloaded {url} ({len(txt.splitlines())} lines)")
            if url.endswith("en-fi.txt"):
                break  # the full dictionary already contains the splits
        except Exception as e:  # noqa: BLE001
            print(f"  could not fetch {url}: {e}")
    if not lines:
        raise RuntimeError(
            "No dictionary. Put an 'english<TAB or space>finnish' file at "
            f"{dest} (one pair per line) and rerun.")
    dest.write_text("\n".join(lines), encoding="utf-8")
    return dest


def read_dictionary(path: Path) -> list[tuple[str, str]]:
    pairs = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) >= 2:
            pairs.append((parts[0].lower(), parts[1].lower()))
    return pairs


def single_token_id(tok, word: str):
    """Token id of ' word' if it is exactly one token in this tokenizer, else None."""
    ids = tok.encode(" " + word, add_special_tokens=False)
    return ids[0] if len(ids) == 1 else None


def build_vocab(dict_pairs, tok_en, tok_fi, n_test=200, seed=0, distractor_frac=0.25):
    """One-to-one EN-FI pairs that are single tokens in each model's OWN tokenizer.

    Returns dict with pairs (en, fi, en_id, fi_id), a stem-disjoint fit/test split
    and unmatched distractor words per language (for the GW test).
    """
    used_en, used_fi = set(), set()
    pairs, en_only, fi_only = [], [], []
    seen_en_only, seen_fi_only = set(), set()
    for en, fi in dict_pairs:
        if not (_EN_RE.match(en) and _FI_RE.match(fi)) or en in EN_STOP or en == fi:
            continue
        ie, if_ = single_token_id(tok_en, en), single_token_id(tok_fi, fi)
        if ie is not None and if_ is not None:
            if en in used_en or fi in used_fi:
                continue
            used_en.add(en); used_fi.add(fi)
            pairs.append({"en": en, "fi": fi, "en_id": ie, "fi_id": if_})
        elif ie is not None and en not in seen_en_only:
            seen_en_only.add(en); en_only.append({"w": en, "id": ie})
        elif if_ is not None and fi not in seen_fi_only:
            seen_fi_only.add(fi); fi_only.append({"w": fi, "id": if_})
    # distractors: single-token words whose translation is NOT in the other set
    en_only = [d for d in en_only if d["w"] not in used_en]
    fi_only = [d for d in fi_only if d["w"] not in used_fi]
    n_dis = int(distractor_frac * len(pairs))
    rng = random.Random(seed)
    rng.shuffle(en_only); rng.shuffle(fi_only)

    # stem-disjoint split (crude stems: first 5 letters on each side)
    idx = list(range(len(pairs)))
    rng.shuffle(idx)
    test = idx[: min(n_test, len(pairs) // 5)]
    test_stems_en = {pairs[i]["en"][:5] for i in test}
    test_stems_fi = {pairs[i]["fi"][:5] for i in test}
    tset = set(test)
    fit = [i for i in range(len(pairs)) if i not in tset
           and pairs[i]["en"][:5] not in test_stems_en
           and pairs[i]["fi"][:5] not in test_stems_fi]
    return {
        "pairs": pairs,
        "fit": sorted(fit),
        "test": sorted(test),
        "en_distractors": en_only[:n_dis],
        "fi_distractors": fi_only[:n_dis],
    }


# ------------------------------------------------------------------ text
def iter_texts(lang: str, local_file: str | None = None):
    """Yield raw text. English: WikiText-103 (the paper's lens corpus).
    Finnish: Finnish Wikipedia. Or a local UTF-8 .txt file."""
    if local_file:
        with open(local_file, encoding="utf-8") as f:
            buf = []
            for line in f:
                buf.append(line)
                if len(buf) >= 200:
                    yield "".join(buf); buf = []
            if buf:
                yield "".join(buf)
        return
    from datasets import load_dataset
    if lang == "en":
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
    else:
        ds = load_dataset("wikimedia/wikipedia", "20231101.fi", split="train", streaming=True)
    buf = []
    for row in ds:
        t = row["text"]
        if t.strip():
            buf.append(t)
        if sum(len(b) for b in buf) > 20000:
            yield "\n".join(buf); buf = []
    if buf:
        yield "\n".join(buf)


def make_passages(tok, texts, n_needed: int, T: int = 128, seed: int = 0) -> torch.Tensor:
    """Non-overlapping T-token windows from a token stream; shuffled."""
    out, stream = [], []
    for txt in texts:
        stream.extend(tok.encode(txt, add_special_tokens=False))
        while len(stream) >= T:
            out.append(stream[:T]); stream = stream[T:]
        if len(out) >= n_needed * 2:  # oversample, then shuffle
            break
    if len(out) < n_needed:
        print(f"  warning: only {len(out)} passages available (wanted {n_needed})")
    g = random.Random(seed)
    g.shuffle(out)
    return torch.tensor(out[:n_needed], dtype=torch.long)
