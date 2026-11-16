"""Level 5 - a linear-chain CRF written from scratch in NumPy.

Model. For tokens x_1..x_T and tags y_1..y_T:

    score(x, y) = start[y_1]
                + sum_t  emit(x_t, y_t)              emit = features . W[:, y_t]
                + sum_t  trans[y_{t-1}, y_t]
                + end[y_T]

    P(y | x) = exp(score(x, y)) / Z(x),   Z(x) = sum over ALL tag sequences

Training minimises   sum_docs [ log Z(x) - score(x, y_gold) ] + l2/2 * ||theta||^2
whose gradient is    expected feature counts - observed feature counts + l2*theta.
  * log Z and the expected counts come from the FORWARD-BACKWARD algorithm.
  * The best sequence at prediction time comes from VITERBI.
  * scipy's L-BFGS does the optimisation.

BIO constraints. "I-X" may only follow "B-X" or "I-X", and a sequence can't
start with "I-X". These are added as fixed -10000 transition scores (not
learned), so the model can never output an invalid sequence, unlike the
logistic regression baseline.

Speed. Documents are sorted by length and processed in buckets, so each
step of forward-backward handles hundreds of documents with one NumPy call.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize

NEG = -1e4    # "impossible" score; finite so exp() never produces NaN


def logsumexp(a: np.ndarray, axis: int) -> np.ndarray:
    m = a.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(a - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def bio_constraints(tags: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Additive masks: 0 where allowed, NEG where BIO forbids it."""
    k = len(tags)
    trans = np.zeros((k, k))
    start = np.zeros(k)
    for j, tj in enumerate(tags):
        if tj.startswith("I-"):
            start[j] = NEG
            for i, ti in enumerate(tags):
                if ti[2:] != tj[2:] or ti == "O":
                    trans[i, j] = NEG
    return trans, start


class _Bucket:
    """Sequences of similar length, padded to the same length T."""

    def __init__(self, X: sp.csr_matrix, lengths: np.ndarray, Y: Optional[np.ndarray]):
        self.X = X                                   # (n_tokens, F)
        self.lengths = lengths                       # (N,)
        n, t = len(lengths), int(lengths.max())
        self.mask = np.arange(t)[None, :] < lengths[:, None]          # (N, T)
        offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]])
        self.idx = np.where(self.mask, offsets[:, None] + np.arange(t)[None, :], 0)
        self.Y = Y                                   # (N, T) or None, padded with 0


class LinearChainCRF:
    def __init__(self, tags: Sequence[str], l2: float = 1.0, max_iter: int = 150,
                 constrain_bio: bool = True, bucket_size: int = 256, verbose: bool = True):
        self.tags = list(tags)
        self.tag_id = {t: i for i, t in enumerate(self.tags)}
        self.l2, self.max_iter, self.verbose = l2, max_iter, verbose
        self.bucket_size = bucket_size
        k = len(self.tags)
        if constrain_bio:
            self.trans_mask, self.start_mask = bio_constraints(self.tags)
        else:
            self.trans_mask, self.start_mask = np.zeros((k, k)), np.zeros(k)
        self.vocab: dict[str, int] = {}
        self.W = self.trans = self.start = self.end = None

    # ------------------------------------------------------------------
    # encoding
    # ------------------------------------------------------------------
    def build_vocab(self, docs: Sequence[Sequence[Sequence[str]]], min_count: int = 2) -> None:
        counts = Counter(f for doc in docs for tok in doc for f in tok)
        self.vocab = {f: i for i, f in enumerate(sorted(f for f, c in counts.items() if c >= min_count))}

    def _matrix(self, docs: Sequence[Sequence[Sequence[str]]]) -> sp.csr_matrix:
        rows, cols = [], []
        r = 0
        for doc in docs:
            for tok in doc:
                ids = [self.vocab[f] for f in tok if f in self.vocab]
                rows.extend([r] * len(ids))
                cols.extend(ids)
                r += 1
        data = np.ones(len(rows))
        return sp.csr_matrix((data, (rows, cols)), shape=(r, len(self.vocab)))

    def _buckets(self, docs, tag_seqs=None) -> list[tuple[np.ndarray, _Bucket]]:
        order = np.argsort([len(d) for d in docs], kind="stable")
        out = []
        for s in range(0, len(order), self.bucket_size):
            ids = order[s:s + self.bucket_size]
            sub = [docs[i] for i in ids]
            lengths = np.array([len(d) for d in sub])
            Y = None
            if tag_seqs is not None:
                Y = np.zeros((len(ids), lengths.max()), dtype=int)
                for r, i in enumerate(ids):
                    Y[r, :lengths[r]] = [self.tag_id[t] for t in tag_seqs[i]]
            out.append((ids, _Bucket(self._matrix(sub), lengths, Y)))
        return out

    # ------------------------------------------------------------------
    # parameters <-> one flat vector (what L-BFGS sees)
    # ------------------------------------------------------------------
    def _unpack(self, theta: np.ndarray):
        f, k = len(self.vocab), len(self.tags)
        W = theta[:f * k].reshape(f, k)
        trans = theta[f * k:f * k + k * k].reshape(k, k)
        start = theta[f * k + k * k:f * k + k * k + k]
        end = theta[f * k + k * k + k:]
        return W, trans, start, end

    # ------------------------------------------------------------------
    # forward-backward for one bucket
    # ------------------------------------------------------------------
    def _bucket_loss_grad(self, b: _Bucket, W, trans, start, end):
        """Loss and gradients for one bucket, via SCALED forward-backward.

        Textbook forward-backward works in log space (log-sum-exp). The scaled
        version (Rabiner, 1989) works with probabilities instead and
        renormalises alpha at every step so nothing underflows; the
        normalisers c_t multiply back up to Z. Each step then becomes a
        matrix multiplication, about 10x faster in NumPy. tests/test_crf.py
        checks it against a brute-force sum over every tag sequence.
        """
        N, T = b.mask.shape
        K = len(self.tags)
        E_flat = b.X @ W                                   # (n_tokens, K)
        E = E_flat[b.idx]                                  # (N, T, K)
        m = b.mask
        Emax = np.where(m, E.max(2), 0.0)                  # shift so exp() can't overflow
        expE = np.exp(E - Emax[:, :, None])
        expT = np.exp(trans + self.trans_mask)             # forbidden moves -> exactly 0
        expS = np.exp(start + self.start_mask)
        expEnd = np.exp(end)

        # forward: alpha_hat[n, t] = P(y_t | x_1..x_t), c[n, t] = normaliser
        alpha = np.empty((N, T, K))
        c = np.ones((N, T))
        a = expS * expE[:, 0]
        c[:, 0] = a.sum(1)
        alpha[:, 0] = a / c[:, 0, None]
        for t in range(1, T):
            a = (alpha[:, t - 1] @ expT) * expE[:, t]
            ct = np.where(m[:, t], a.sum(1), 1.0)
            c[:, t] = ct
            alpha[:, t] = np.where(m[:, t, None], a / ct[:, None], alpha[:, t - 1])
        z_end = (alpha[:, -1] * expEnd).sum(1)
        logZ = np.log(c).sum(1) + Emax.sum(1) + np.log(z_end)

        # backward, scaled with the same c so that P(y_t) = alpha_hat * beta_hat
        beta = np.empty((N, T, K))
        last_beta = expEnd[None, :] / z_end[:, None]
        beta[:, -1] = last_beta
        for t in range(T - 2, -1, -1):
            bt = ((expE[:, t + 1] * beta[:, t + 1]) @ expT.T) / c[:, t + 1, None]
            beta[:, t] = np.where(m[:, t + 1, None], bt, last_beta)

        # gold path score
        Y = b.Y
        rows = np.arange(N)[:, None]
        cols = np.arange(T)[None, :]
        last = b.lengths - 1
        gold = (E[rows, cols, Y] * m).sum(1)
        gold += (trans[Y[:, :-1], Y[:, 1:]] * m[:, 1:]).sum(1)
        gold += start[Y[:, 0]] + end[Y[np.arange(N), last]]
        loss = float((logZ - gold).sum())

        # node marginals P(y_t = k) -> emission + start/end gradients
        P = alpha * beta * m[:, :, None]
        G_flat = np.zeros_like(E_flat)
        np.add.at(G_flat, b.idx[m], P[m])
        np.add.at(G_flat, (b.idx[m], Y[m]), -1.0)
        gW = b.X.T @ G_flat

        g_start = P[:, 0].sum(0)
        np.add.at(g_start, Y[:, 0], -1.0)
        g_end = P[np.arange(N), last].sum(0)
        np.add.at(g_end, Y[np.arange(N), last], -1.0)

        # pair marginals P(y_{t-1}=i, y_t=j), summed over documents
        #   = alpha_hat[t-1, i] * expT[i, j] * expE[t, j] * beta_hat[t, j] / c[t]
        # -> one (K x N) @ (N x K) matrix product per time step
        g_trans = np.zeros((K, K))
        for t in range(1, T):
            right = (expE[:, t] * beta[:, t]) * (m[:, t] / c[:, t])[:, None]
            g_trans += alpha[:, t - 1].T @ right
        g_trans *= expT
        np.add.at(g_trans, (Y[:, :-1][m[:, 1:]], Y[:, 1:][m[:, 1:]]), -1.0)

        return loss, gW, g_trans, g_start, g_end

    def _objective(self, theta: np.ndarray, buckets) -> tuple[float, np.ndarray]:
        W, trans, start, end = self._unpack(theta)
        loss = 0.0
        gW, gT = np.zeros_like(W), np.zeros_like(trans)
        gS, gE = np.zeros_like(start), np.zeros_like(end)
        for _, b in buckets:
            l, a, t, s, e = self._bucket_loss_grad(b, W, trans, start, end)
            loss += l
            gW += a
            gT += t
            gS += s
            gE += e
        grad = np.concatenate([gW.ravel(), gT.ravel(), gS, gE])
        loss += 0.5 * self.l2 * float(theta @ theta)
        grad += self.l2 * theta
        return loss, grad

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def fit(self, docs: Sequence[Sequence[Sequence[str]]], tag_seqs: Sequence[Sequence[str]],
            min_count: int = 2, init: Optional[np.ndarray] = None) -> "LinearChainCRF":
        if not self.vocab:
            self.build_vocab(docs, min_count)
        buckets = self._buckets(docs, tag_seqs)
        k = len(self.tags)
        n_params = len(self.vocab) * k + k * k + 2 * k
        theta0 = np.zeros(n_params) if init is None else init
        t0 = time.time()
        it = [0]

        def cb(_):
            it[0] += 1
            if self.verbose and it[0] % 10 == 0:
                print(f"    iter {it[0]:>4}  ({time.time() - t0:.0f}s)", flush=True)

        res = minimize(self._objective, theta0, args=(buckets,), jac=True, method="L-BFGS-B",
                       options={"maxiter": self.max_iter}, callback=cb)
        self.theta = res.x
        self.W, self.trans, self.start, self.end = self._unpack(res.x)
        if self.verbose:
            print(f"    done: {res.nit} iterations, loss {res.fun:.1f}, {time.time() - t0:.0f}s"
                  f"  ({len(self.vocab):,} features)")
        return self

    def predict(self, docs: Sequence[Sequence[Sequence[str]]]) -> list[list[str]]:
        out: list[Optional[list[str]]] = [None] * len(docs)
        Tr = self.trans + self.trans_mask
        S = self.start + self.start_mask
        K = len(self.tags)
        for ids, b in self._buckets(docs):
            E = (b.X @ self.W)[b.idx]
            N, T = b.mask.shape
            delta = np.empty((N, T, K))
            back = np.zeros((N, T, K), dtype=int)
            delta[:, 0] = S + E[:, 0]
            ident = np.broadcast_to(np.arange(K), (N, K))
            for t in range(1, T):
                s = delta[:, t - 1, :, None] + Tr[None]
                best = s.argmax(1)
                d = np.take_along_axis(s, best[:, None, :], 1)[:, 0] + E[:, t]
                keep = b.mask[:, t, None]
                delta[:, t] = np.where(keep, d, delta[:, t - 1])
                back[:, t] = np.where(keep, best, ident)
            cur = (delta[:, -1] + self.end).argmax(1)
            path = np.empty((N, T), dtype=int)
            for t in range(T - 1, -1, -1):
                path[:, t] = cur
                cur = back[np.arange(N), t, cur]
            for r, i in enumerate(ids):
                out[i] = [self.tags[j] for j in path[r, :b.lengths[r]]]
        return out  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # inspection and persistence
    # ------------------------------------------------------------------
    def top_features(self, tag: str, k: int = 10) -> list[tuple[str, float]]:
        names = sorted(self.vocab, key=self.vocab.get)
        col = self.W[:, self.tag_id[tag]]
        best = np.argsort(-col)[:k]
        return [(names[i], float(col[i])) for i in best]

    def top_transitions(self, k: int = 10) -> list[tuple[str, str, float]]:
        flat = [(self.tags[i], self.tags[j], float(self.trans[i, j]))
                for i in range(len(self.tags)) for j in range(len(self.tags))
                if self.trans_mask[i, j] == 0]
        return sorted(flat, key=lambda x: -x[2])[:k]

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path.with_suffix(".npz"), theta=self.theta)
        path.with_suffix(".json").write_text(json.dumps(
            {"tags": self.tags, "l2": self.l2, "vocab": sorted(self.vocab, key=self.vocab.get)}))

    @classmethod
    def load(cls, path: Path) -> "LinearChainCRF":
        path = Path(path)
        meta = json.loads(path.with_suffix(".json").read_text())
        crf = cls(meta["tags"], l2=meta["l2"], verbose=False)
        crf.vocab = {f: i for i, f in enumerate(meta["vocab"])}
        crf.theta = np.load(path.with_suffix(".npz"))["theta"]
        crf.W, crf.trans, crf.start, crf.end = crf._unpack(crf.theta)
        return crf
