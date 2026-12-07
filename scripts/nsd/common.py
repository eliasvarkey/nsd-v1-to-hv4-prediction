"""Shared helpers for the NSD (Algonauts 2023) V1 -> V4 analysis.

Everything here uses numpy only, so it runs in any environment.
Rule followed throughout: every choice (standardization, alpha, rank, kernel width)
is fit on training images only. The held-out test images are touched once, for the
final evaluation.
"""
import json, os
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA = os.path.join(ROOT, "data", "nsd")
OUT = os.path.join(ROOT, "outputs_nsd")
SUBJECTS = list(range(1, 9))
AREAS = ["V1", "V2", "V3", "hV4"]
TEST_FRACTION = 0.2
SPLIT_SEED = 0
N_FOLDS = 5
ALPHAS = np.logspace(-1, 6, 22)
RANKS = [4, 8, 16, 32, 64, 128, 256, 512, 768, 1024]


def subj_dir(s):
    d = os.path.join(OUT, f"subj{s:02d}")
    os.makedirs(d, exist_ok=True)
    return d


def load_subject(s):
    z = np.load(os.path.join(DATA, f"subj{s:02d}", "early_visual.npz"))
    return {a: z[a].astype(np.float64) for a in AREAS}


def get_split(s, n):
    """Fixed train/test split per subject, saved to disk so every stage uses the same one."""
    path = os.path.join(subj_dir(s), "split.npz")
    if os.path.exists(path):
        z = np.load(path)
        assert z["train"].size + z["test"].size == n
        return z["train"], z["test"]
    rng = np.random.default_rng(SPLIT_SEED + s)
    perm = rng.permutation(n)
    n_test = int(round(TEST_FRACTION * n))
    test, train = np.sort(perm[:n_test]), np.sort(perm[n_test:])
    np.savez(path, train=train, test=test)
    return train, test


def kfold(n, k=N_FOLDS, seed=0):
    perm = np.random.default_rng(seed).permutation(n)
    folds = np.array_split(perm, k)
    for i in range(k):
        val = np.sort(folds[i])
        fit = np.sort(np.concatenate([folds[j] for j in range(k) if j != i]))
        yield fit, val


class Standardizer:
    def fit(self, X):
        self.mu = X.mean(0, keepdims=True)
        sd = X.std(0, keepdims=True)
        self.sd = np.where(sd > 0, sd, 1.0)
        return self

    def __call__(self, X):
        return (X - self.mu) / self.sd


def colwise_r(Y, P):
    """Pearson r per column (vertex)."""
    Yc = Y - Y.mean(0)
    Pc = P - P.mean(0)
    den = np.sqrt((Yc ** 2).sum(0) * (Pc ** 2).sum(0))
    return np.where(den > 0, (Yc * Pc).sum(0) / np.where(den > 0, den, 1), 0.0)


class RidgeSVD:
    """Closed-form ridge on centred data; one SVD gives every alpha."""

    def fit(self, X, Y):
        self.xm, self.ym = X.mean(0, keepdims=True), Y.mean(0, keepdims=True)
        U, self.s, Vt = np.linalg.svd(X - self.xm, full_matrices=False)
        self.V = Vt.T
        self.UtY = U.T @ (Y - self.ym)
        return self

    def coef(self, alpha):
        return self.V @ ((self.s / (self.s ** 2 + alpha))[:, None] * self.UtY)

    def predict(self, X, alpha, W=None):
        W = self.coef(alpha) if W is None else W
        return (X - self.xm) @ W + self.ym


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
