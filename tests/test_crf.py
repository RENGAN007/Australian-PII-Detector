"""Level 5 tests: prove the CRF maths against brute force on tiny problems.

With 5 tags and up to 5 tokens there are at most 5^5 = 3,125 tag sequences,
so we can score every one of them directly and compare.
"""

import itertools

import numpy as np
import pytest
from scipy.optimize import approx_fprime
from scipy.special import logsumexp

from aupii.crf import NEG, LinearChainCRF, bio_constraints

TAGS = ["O", "B-A", "I-A", "B-B", "I-B"]


def random_problem(seed=0, n_docs=7):
    rng = np.random.default_rng(seed)
    docs, tags = [], []
    for _ in range(n_docs):
        n = int(rng.integers(1, 6))
        docs.append([[f"f{rng.integers(0, 6)}", f"g{rng.integers(0, 4)}", "bias"] for _ in range(n)])
        y = []
        for _ in range(n):
            t = str(rng.choice(TAGS))
            if t.startswith("I-") and not (y and y[-1][2:] == t[2:]):
                t = "B-" + t[2:]
            y.append(t)
        tags.append(y)
    crf = LinearChainCRF(TAGS, l2=0.3, verbose=False, bucket_size=3)
    crf.build_vocab(docs, min_count=1)
    k = len(TAGS)
    theta = rng.normal(size=len(crf.vocab) * k + k * k + 2 * k)
    return crf, docs, tags, theta


def all_path_scores(crf, doc, theta):
    W, T, S, E = crf._unpack(theta)
    em = crf._matrix([doc]) @ W
    Tm, Sm = T + crf.trans_mask, S + crf.start_mask
    paths = list(itertools.product(range(len(TAGS)), repeat=len(doc)))
    scores = [Sm[p[0]] + em[0, p[0]] + sum(Tm[p[i - 1], p[i]] + em[i, p[i]] for i in range(1, len(doc)))
              + E[p[-1]] for p in paths]
    return paths, np.array(scores)


@pytest.mark.parametrize("scale", [0.5, 5.0])
def test_loss_equals_brute_force(scale):
    crf, docs, tags, theta = random_problem()
    theta = theta * scale
    brute = 0.0
    for doc, y in zip(docs, tags):
        paths, scores = all_path_scores(crf, doc, theta)
        gold = scores[paths.index(tuple(crf.tag_id[t] for t in y))]
        brute += logsumexp(scores) - gold
    W, T, S, E = crf._unpack(theta)
    fast = sum(crf._bucket_loss_grad(b, W, T, S, E)[0] for _, b in crf._buckets(docs, tags))
    assert fast == pytest.approx(brute, rel=1e-9)


def test_gradient_matches_finite_differences():
    crf, docs, tags, theta = random_problem(seed=1)
    theta = theta * 0.5
    buckets = crf._buckets(docs, tags)
    numeric = approx_fprime(theta, lambda x: crf._objective(x, buckets)[0], 1e-6)
    analytic = crf._objective(theta, buckets)[1]
    assert np.linalg.norm(numeric - analytic) / np.linalg.norm(numeric) < 1e-5


def test_viterbi_finds_the_best_path():
    crf, docs, _, theta = random_problem(seed=2, n_docs=10)
    crf.theta = theta
    crf.W, crf.trans, crf.start, crf.end = crf._unpack(theta)
    preds = crf.predict(docs)
    for doc, pred in zip(docs, preds):
        paths, scores = all_path_scores(crf, doc, theta)
        best = paths[int(np.argmax(scores))]
        assert pred == [TAGS[i] for i in best]


def test_bio_constraints():
    trans, start = bio_constraints(TAGS)
    t = {tag: i for i, tag in enumerate(TAGS)}
    assert trans[t["O"], t["I-A"]] == NEG          # O -> I-A forbidden
    assert trans[t["B-B"], t["I-A"]] == NEG        # B-B -> I-A forbidden
    assert trans[t["B-A"], t["I-A"]] == 0          # B-A -> I-A allowed
    assert trans[t["I-A"], t["I-A"]] == 0
    assert start[t["I-A"]] == NEG and start[t["B-A"]] == 0


def test_predictions_are_always_valid_bio():
    # random weights that LOVE the I- tags: still no invalid sequence
    crf, docs, _, theta = random_problem(seed=3, n_docs=30)
    W, T, S, E = crf._unpack(theta)
    W[:, [1, 3]] -= 5          # B- tags unattractive
    W[:, [2, 4]] += 5          # I- tags attractive
    crf.theta = theta
    crf.W, crf.trans, crf.start, crf.end = W, T, S, E

    def valid(seq):   # structure only (is_valid_bio also wants real project labels)
        prev = "O"
        for tag in seq:
            if tag.startswith("I-") and prev[2:] != tag[2:]:
                return False
            prev = tag
        return True

    preds = crf.predict(docs)
    assert any(t.startswith("I-") for p in preds for t in p)   # the test bites
    assert all(valid(p) for p in preds)


def test_learns_a_simple_pattern():
    # "num" tokens after "id" are entity A; everything else is O
    docs = [[["w=id"], ["w=num"], ["w=x"]], [["w=x"], ["w=id"], ["w=num"], ["w=num"]],
            [["w=num"], ["w=x"]]] * 20
    tags = [["O", "B-A", "O"], ["O", "O", "B-A", "I-A"], ["O", "O"]] * 20
    crf = LinearChainCRF(TAGS, l2=0.1, verbose=False).fit(
        [[f + ["-1:" + (doc[i - 1][0] if i else "PAD")] for i, f in enumerate(doc)] for doc in docs],
        tags, min_count=1)
    test = [[["w=x", "-1:PAD"], ["w=id", "-1:w=x"], ["w=num", "-1:w=id"], ["w=num", "-1:w=num"]]]
    assert crf.predict(test) == [["O", "O", "B-A", "I-A"]]


def test_save_and_load(tmp_path):
    crf, docs, tags, _ = random_problem(seed=4)
    crf.max_iter = 20
    crf.fit(docs, tags)
    crf.save(tmp_path / "m")
    again = LinearChainCRF.load(tmp_path / "m")
    assert again.predict(docs) == crf.predict(docs)
