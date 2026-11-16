"""Level 5 tests: token features and the ML glue code."""

import json

from aupii.bio import TAGS
from aupii.crf import LinearChainCRF
from aupii.features import _digit_runs, doc_features, short_shape
from aupii.ml import TaggerDetector, prepare, train_gazetteer
from aupii.tokenizer import tokenize
from build_dataset import build


def feats_for(text, word, gaz=frozenset()):
    toks = tokenize(text)
    feats = doc_features(text, toks, gaz)
    return next(f for t, f in zip(toks, feats) if t.text == word)


def test_short_shape():
    assert short_shape("PA1234567") == "Xd"
    assert short_shape("Priya") == "Xx"


def test_identity_shape_and_context():
    f = feats_for("TFN: 123 456 782", "456")
    for expected in ("bias", "w=456", "shape=ddd", "is_digit", "-1:w=123", "+1:w=782", "-2:w=:"):
        assert expected in f


def test_checksum_run_features():
    f = feats_for("TFN: 123 456 782", "123")
    assert {"run_len=9", "run_tfn", "run_first", "run_tfn&run_first"} <= set(f)
    f_bad = feats_for("TFN: 123 456 789", "123")
    assert "run_tfn" not in f_bad


def test_sub_runs_find_entities_glued_together():
    # BSB + account form one 14-digit run, but the phone-like / TFN-like
    # pieces inside are still checked separately
    text = "pay 123 456 782 0412 345 678"
    f = feats_for(text, "456")
    assert "in_tfn&inside" in f
    f2 = feats_for(text, "0412")
    assert "in_phone&first" in f2


def test_digit_runs():
    text = "063-123 1234 5678, then 99"
    toks = tokenize(text)
    runs = [(toks[a].text, toks[b].text) for a, b in _digit_runs(toks, text)]
    assert runs == [("063", "5678"), ("99", "99")]


def test_cue_features():
    f = feats_for("Medicare No: 2123 45670 1", "2123")
    assert "cue=AU_MEDICARE" in f and "cue_near=AU_MEDICARE" in f
    assert "is_cue=AU_MEDICARE" in feats_for("Medicare No: 2123 45670 1", "Medicare")


def test_gazetteer_feature_only_for_listed_names():
    assert "gaz" in feats_for("Dear Priya", "Priya", frozenset({"priya"}))
    assert "gaz" not in feats_for("Dear Priya", "Priya", frozenset())
    assert "-1:gaz" in feats_for("Priya Nguyen", "Nguyen", frozenset({"priya"}))


def test_layout_features():
    f = feats_for("Name: Priya\nDOB: 03/04/1990", "Priya")
    assert "nl_after" in f


def test_train_gazetteer_is_half_and_stable(tmp_path):
    names = [f"name{i}" for i in range(400)]
    (tmp_path / "m.json").write_text(json.dumps(
        {"first_names": {"train": names[:200]}, "last_names": {"train": names[200:]}}))
    g1 = train_gazetteer(tmp_path / "m.json")
    g2 = train_gazetteer(tmp_path / "m.json")
    assert g1 == g2                       # crc32, not hash(): same every run
    assert 150 < len(g1) < 250            # roughly half


def test_tagger_detector_end_to_end():
    data, _ = build({"train": 300, "val": 20, "test": 20}, 4, 0.15, (0.6, 0.2, 0.2))
    _, feats, tags = prepare(data["train"], frozenset())
    crf = LinearChainCRF(TAGS, l2=1.0, max_iter=40, verbose=False).fit(feats, tags)
    det = TaggerDetector(crf, frozenset())
    ents = det.detect("Hi, my TFN is 123 456 782.")
    assert all(set(e) == {"start", "end", "label"} for e in ents)
    assert det.detect("") == []
