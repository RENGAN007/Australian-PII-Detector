"""Level 5 - glue between documents, features, ML taggers and the shared
detect(text) interface, so Level 8 can score every model the same way.
"""

from __future__ import annotations

import json
import zlib
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .bio import bio_to_spans, spans_to_bio
from .crf import LinearChainCRF
from .features import doc_features
from .tokenizer import Token, tokenize


def load_split(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def train_gazetteer(manifest_path: Path, fraction: float = 0.5) -> frozenset[str]:
    """A name list for the `gaz` feature: HALF of the train names.

    Why not all of them? If every training name is in the gazetteer, then on
    training data "in gazetteer" means "is a PERSON" 100% of the time, and the
    model learns to rely on that one feature. Val/test names are never in the
    list, so PERSON recall collapses (val F1 0.28 in our first run). With
    half the names listed, the model sees training names both inside and
    outside the list and has to learn context and shape as well.

    The half is chosen with crc32, not Python's hash(), because hash() of a
    string changes every time Python starts, which would make runs
    unreproducible.
    """
    m = json.loads(Path(manifest_path).read_text())
    names = {n.lower() for n in m["first_names"]["train"] + m["last_names"]["train"]}
    cut = int(fraction * 2**32)
    return frozenset(n for n in names if zlib.crc32(n.encode()) < cut)


def prepare(docs: Sequence[dict], gazetteer: Iterable[str]):
    """-> tokens, features and gold BIO tags for each document."""
    tokens, feats, tags = [], [], []
    for d in docs:
        toks = tokenize(d["text"])
        tokens.append(toks)
        feats.append(doc_features(d["text"], toks, gazetteer))
        tags.append(spans_to_bio(toks, d.get("entities", []))[0])
    return tokens, feats, tags


def tags_to_entities(tokens: Sequence[Token], tags: Sequence[str]) -> list[dict]:
    return [{"start": s["start"], "end": s["end"], "label": s["label"]}
            for s in bio_to_spans(tokens, tags)]


# ----------------------------------------------------------------------
# Logistic regression: every token classified on its own
# ----------------------------------------------------------------------

class LogRegTagger:
    """Softmax regression over [hand-made features | TF-IDF char n-grams].

    The char n-grams (2-4 characters, within the token) let an unseen word
    like 'Nguyen' share evidence with seen words containing 'guy' or 'uyen'.
    Each token is decided independently, so nothing stops it predicting an
    invalid sequence such as 'O I-AU_TFN'.
    """

    def __init__(self, C: float = 1.0, max_iter: int = 300):
        self.C = C
        self.dv = DictVectorizer()
        self.tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2,
                                     sublinear_tf=True, lowercase=True)
        self.clf = LogisticRegression(C=C, max_iter=max_iter)

    @staticmethod
    def _flat(feats, tokens):
        dicts = [{f: 1 for f in tok} for doc in feats for tok in doc]
        words = [t.norm for doc in tokens for t in doc]
        return dicts, words

    def fit(self, feats, tokens, tags) -> "LogRegTagger":
        dicts, words = self._flat(feats, tokens)
        X = sp.hstack([self.dv.fit_transform(dicts), self.tfidf.fit_transform(words)]).tocsr()
        self.clf.fit(X, [t for doc in tags for t in doc])
        return self

    def predict(self, feats, tokens) -> list[list[str]]:
        dicts, words = self._flat(feats, tokens)
        X = sp.hstack([self.dv.transform(dicts), self.tfidf.transform(words)]).tocsr()
        flat = self.clf.predict(X)
        out, i = [], 0
        for doc in tokens:
            out.append(list(flat[i:i + len(doc)]))
            i += len(doc)
        return out


# ----------------------------------------------------------------------
# detect(text) wrappers - same interface as RuleDetector
# ----------------------------------------------------------------------

class TaggerDetector:
    """Wraps a CRF or LogRegTagger so it answers detect(text) like the rules."""

    def __init__(self, tagger, gazetteer: Iterable[str]):
        self.tagger = tagger
        self.gazetteer = frozenset(gazetteer)

    def detect(self, text: str) -> list[dict]:
        toks = tokenize(text)
        if not toks:
            return []
        feats = [doc_features(text, toks, self.gazetteer)]
        if isinstance(self.tagger, LinearChainCRF):
            tags = self.tagger.predict(feats)[0]
        else:
            tags = self.tagger.predict(feats, [toks])[0]
        return tags_to_entities(toks, tags)
