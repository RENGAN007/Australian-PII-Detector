"""Level 5 - train the classical ML baselines, tune on VAL, score TEST once.

    python run_ml.py                      # both models
    python run_ml.py --models crf         # just the CRF
    python run_ml.py --crf-l2 0.3 1 3     # custom regularisation grid

Models:
  logreg  logistic regression, one token at a time
          (hand-made features + TF-IDF character n-grams)
  crf     our NumPy linear-chain CRF (same hand-made features, plus learned
          tag-to-tag transitions and BIO constraints)

Writes results/{logreg,crf}_{val,test}.json and models/crf.{npz,json}.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from aupii.bio import TAGS, is_valid_bio
from aupii.crf import LinearChainCRF
from aupii.evaluate import Scores
from aupii.ml import LogRegTagger, load_split, prepare, tags_to_entities, train_gazetteer
from run_rules import show_errors


def score(docs, tokens, pred_tags) -> tuple[Scores, list[dict]]:
    s, errors = Scores(), []
    for doc, toks, tags in zip(docs, tokens, pred_tags):
        for err in s.add(doc["entities"], tags_to_entities(toks, tags)):
            errors.append({**err, "doc_id": doc["id"], "text": doc["text"]})
    return s, errors


def invalid_share(pred_tags) -> float:
    return sum(not is_valid_bio(t) for t in pred_tags) / len(pred_tags)


def report(name: str, data: dict, preds: dict, out: Path, n_errors: int) -> None:
    for split in ("val", "test"):
        docs, tokens, _, _ = data[split]
        s, errors = score(docs, tokens, preds[split])
        (out / f"{name}_{split}.json").write_text(json.dumps(s.summary(), indent=2))
        print(f"\n===== {name.upper()} - {split.upper()} (strict entity-level) =====")
        print(s.table())
        print("error categories:", dict(s.categories))
        print(f"documents with an invalid BIO sequence: {invalid_share(preds[split]):.1%}")
        if split == "test" and n_errors:
            show_errors(errors, n_errors)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--models", nargs="+", default=["logreg", "crf"], choices=["logreg", "crf"])
    p.add_argument("--logreg-C", nargs="+", type=float, default=[0.03,0.3, 1.0, 3.0])
    p.add_argument("--crf-l2", nargs="+", type=float, default=[10.0, 3.0, 1.0, 0.3, 0.03])
    p.add_argument("--max-iter", type=int, default=200)
    p.add_argument("--errors", type=int, default=3)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    gaz = train_gazetteer(args.data / "manifest.json")
    print("Extracting features ...")
    data = {}
    for split in ("train", "val", "test"):
        docs = load_split(args.data / f"{split}.jsonl")
        data[split] = (docs, *prepare(docs, gaz))
    _, tr_tok, tr_feat, tr_tags = data["train"]

    def val_f1(pred_tags) -> float:
        docs, tokens, _, _ = data["val"]
        return score(docs, tokens, pred_tags)[0].micro()["f1"]

    # ------------------------------------------------------------------
    if "logreg" in args.models:
        print("\n### Logistic regression: tuning C on val")
        best = None
        for C in args.logreg_C:
            t = time.time()
            model = LogRegTagger(C=C).fit(tr_feat, tr_tok, tr_tags)
            f = val_f1(model.predict(data["val"][2], data["val"][1]))
            print(f"  C={C:<5} val micro F1 {f:.3f}  ({time.time() - t:.0f}s)")
            if best is None or f > best[0]:
                best = (f, C, model)
        print(f"  -> best C = {best[1]}")
        model = best[2]
        preds = {s: model.predict(data[s][2], data[s][1]) for s in ("val", "test")}
        report("logreg", data, preds, args.out, args.errors)

    # ------------------------------------------------------------------
    if "crf" in args.models:
        print("\n### CRF: tuning L2 on val (strongest regularisation first, warm-started)")
        crf = LinearChainCRF(TAGS, max_iter=args.max_iter)
        crf.build_vocab(tr_feat, min_count=2)
        best, theta = None, None
        for l2 in sorted(args.crf_l2, reverse=True):
            crf.l2 = l2
            print(f"  l2={l2}")
            crf.fit(tr_feat, tr_tags, init=theta)
            theta = crf.theta.copy()
            f = val_f1(crf.predict(data["val"][2]))
            print(f"  l2={l2:<5} val micro F1 {f:.3f}")
            if best is None or f > best[0]:
                best = (f, l2, theta)
        print(f"  -> best l2 = {best[1]}")
        crf.l2 = best[1]
        crf.theta = best[2]
        crf.W, crf.trans, crf.start, crf.end = crf._unpack(best[2])
        crf.save(Path("models") / "crf")

        print("\n--- what the CRF learned: top features ---")
        for tag in ("B-AU_ACN", "B-AU_TFN", "B-PERSON", "I-PERSON"):
            feats = ", ".join(f"{n} ({w:+.2f})" for n, w in crf.top_features(tag, 6))
            print(f"  {tag:<10} {feats}")
        print("--- top transitions ---")
        print("  " + ", ".join(f"{a}->{b} ({w:+.2f})" for a, b, w in crf.top_transitions(6)))

        preds = {s: crf.predict(data[s][2]) for s in ("val", "test")}
        report("crf", data, preds, args.out, args.errors)

    # ------------------------------------------------------------------
    print("\n===== TEST summary (micro F1 / macro F1) =====")
    for name in ("rules", "logreg", "crf"):
        path = args.out / f"{name}_test.json"
        if path.exists():
            r = json.loads(path.read_text())
            print(f"  {name:<7} {r['micro']['f1']:.3f} / {r['macro_f1']:.3f}")


if __name__ == "__main__":
    main()
