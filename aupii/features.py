"""Level 5 - hand-designed token features for the ML models.

Each token becomes a list of binary feature names (strings), e.g.

    "123" in "TFN: 123 456 782" ->
      ["bias", "w=123", "shape=ddd", "sshape=d", "is_digit", "len=3",
       "-1:w=:", "-2:w=tfn", "cue=AU_TFN", "cue_near", "run_len=9",
       "run_tfn", "run_first", ...]

The model then learns one weight per (feature, tag) pair. Features come in
families, matching the Level 5 topics:

  identity  w=, prefix/suffix          what the token is
  shape     shape=, sshape=, flags     what it looks like (Xxxx, ddd)
  context   -2:/-1:/+1:/+2:            its neighbours
  layout    nl_before, nl_after        line breaks (forms put fields on lines)
  cues      cue=LABEL, is_cue=LABEL    Level 4's cue lexicon, as an input
  checksum  run_tfn, run_abn, ...      Level 1's validators, as an input
  gazetteer gaz, -1:gaz, +1:gaz        known names (TRAIN names only)

A "run" is a sequence of digit tokens joined by single spaces or hyphens,
like "123 456 782". Checksum features describe the whole run, so every
token in a TFN knows "I am part of a valid TFN".
"""

from __future__ import annotations

import re
from typing import Iterable, Optional, Sequence

from . import validators as v
from .rules import WINDOW, CueIndex
from .tokenizer import Token, tokenize, word_shape

_CUES = CueIndex()


def short_shape(token: str) -> str:
    """Collapse repeats: 'XXddddddd' -> 'Xd', 'Xxxxx' -> 'Xx'."""
    return re.sub(r"(.)\1+", r"\1", word_shape(token))


def _bucket(n: int, edges: Sequence[int]) -> str:
    for e in edges:
        if n <= e:
            return str(e)
    return f"{edges[-1]}+"


def _digit_runs(tokens: Sequence[Token], text: str) -> list[tuple[int, int]]:
    """[first, last] token index of each run of digit tokens joined by one
    space or hyphen: '123 456 782' -> one run of 3 tokens."""
    runs, i = [], 0
    while i < len(tokens):
        if not tokens[i].text.isdigit():
            i += 1
            continue
        j = i
        while True:
            # digit, then optionally a "-" token, then digit, with at most one
            # space between pieces
            k = j + 1
            if k < len(tokens) and tokens[k].text == "-" and k + 1 < len(tokens):
                gap1 = text[tokens[j].end:tokens[k].start]
                gap2 = text[tokens[k].end:tokens[k + 1].start]
                if gap1 == "" and gap2 == "" and tokens[k + 1].text.isdigit():
                    j = k + 1
                    continue
            if k < len(tokens) and tokens[k].text.isdigit() and text[tokens[j].end:tokens[k].start] == " ":
                j = k
                continue
            break
        runs.append((i, j))
        i = j + 1
    return runs


def _run_features(run_text: str) -> list[str]:
    digits = v.normalise(run_text)
    feats = [f"run_len={len(digits)}"]
    checks = (("run_tfn", v.is_valid_tfn), ("run_abn", v.is_valid_abn),
              ("run_acn", v.is_valid_acn), ("run_medicare", v.is_valid_medicare),
              ("run_phone", v.is_valid_phone))
    feats += [name for name, fn in checks if fn(run_text)]
    if len(digits) != len(run_text):
        feats.append("run_separated")
    return feats


def doc_features(text: str, tokens: Optional[Sequence[Token]] = None,
                 gazetteer: Iterable[str] = frozenset()) -> list[list[str]]:
    """Feature lists for every token of one document."""
    tokens = list(tokens) if tokens is not None else tokenize(text)
    gaz = gazetteer if isinstance(gazetteer, (set, frozenset)) else frozenset(gazetteer)
    n = len(tokens)
    norms = [t.norm for t in tokens]
    lowers = [w.lower() for w in norms]

    # --- per-token basics, computed once and reused for context ---------
    basic = []
    for w, low in zip(norms, lowers):
        f = [f"w={low}", f"shape={word_shape(w)[:12]}", f"sshape={short_shape(w)}",
             f"len={_bucket(len(w), (1, 2, 3, 4, 6, 9))}"]
        if w.isdigit():
            f.append("is_digit")
        elif w.isalpha():
            f.append("is_alpha")
            if w.istitle():
                f.append("is_title")
            elif w.isupper():
                f.append("is_upper")
            elif w.islower():
                f.append("is_lower")
        elif any(c.isdigit() for c in w) and any(c.isalpha() for c in w):
            f.append("alnum_mix")
        if "@" in w:
            f.append("has_at")
        if len(w) > 1 and not w.isdigit():
            f += [f"p{k}={low[:k]}" for k in (1, 2, 3) if len(low) >= k]
            f += [f"s{k}={low[-k:]}" for k in (1, 2, 3) if len(low) >= k]
        if low in gaz:
            f.append("gaz")
        basic.append(f)

    # --- cues: nearest cue in the previous WINDOW chars -----------------
    hits = sorted(_CUES.find(text), key=lambda h: (h.end, h.end - h.start))
    cue_feats: list[list[str]] = []
    for t in tokens:
        own = [h for h in hits if h.start <= t.start < h.end]
        before = [h for h in hits if t.start - WINDOW <= h.end <= t.start]
        f = [f"is_cue={own[-1].label}"] if own else []
        if before:
            near = before[-1]
            f.append(f"cue={near.label}")
            if t.start - near.end <= 25:
                f.append(f"cue_near={near.label}")
        cue_feats.append(f)

    # --- checksum runs --------------------------------------------------
    # Whole run: its length and which checks it passes. Sub-runs: a run can
    # glue two entities together ("063-123 1234 5678" = BSB + account), so
    # every contiguous piece is checked too, and its tokens get "in_tfn" etc.
    run_feats: list[list[str]] = [[] for _ in range(n)]
    for a, b in _digit_runs(tokens, text):
        rf = _run_features(text[tokens[a].start:tokens[b].end])
        for i in range(a, b + 1):
            pos = "run_first" if i == a else "run_inside"
            run_feats[i] = rf + [pos] + [f"{r}&{pos}" for r in rf if r != "run_separated"]
        digit_idx = [i for i in range(a, b + 1) if tokens[i].text.isdigit()]
        for x, s in enumerate(digit_idx):
            for e in digit_idx[x:x + 6]:
                if (s, e) == (a, b):
                    continue
                for name in _run_features(text[tokens[s].start:tokens[e].end])[1:]:
                    if name == "run_separated":
                        continue
                    tag = name.replace("run_", "in_")
                    for i in range(s, e + 1):
                        run_feats[i].append(f"{tag}&{'first' if i == s else 'inside'}")
    run_feats = [sorted(set(f)) for f in run_feats]

    # --- assemble with context window -----------------------------------
    out = []
    for i, t in enumerate(tokens):
        f = ["bias"] + basic[i] + cue_feats[i] + run_feats[i]
        gap_before = text[tokens[i - 1].end:t.start] if i > 0 else "\n"
        gap_after = text[t.end:tokens[i + 1].start] if i + 1 < n else "\n"
        if "\n" in gap_before:
            f.append("nl_before")
        if "\n" in gap_after:
            f.append("nl_after")
        if i == 0:
            f.append("BOS")
        if i == n - 1:
            f.append("EOS")
        for off in (-2, -1, 1, 2):
            j = i + off
            if 0 <= j < n:
                f.append(f"{off:+d}:w={lowers[j]}")
                f.append(f"{off:+d}:sshape={short_shape(norms[j])}")
                if abs(off) == 1:
                    if "gaz" in basic[j]:
                        f.append(f"{off:+d}:gaz")
                    if norms[j].istitle():
                        f.append(f"{off:+d}:is_title")
            else:
                f.append(f"{off:+d}:PAD")
        # a few useful conjunctions
        if i > 0:
            f.append(f"-1:w|w={lowers[i - 1]}|{lowers[i]}")
        out.append(f)
    return out
