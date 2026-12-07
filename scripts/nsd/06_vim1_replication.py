"""Stage 6: replication on vim-1 (Kay et al. 2008), both subjects.

Same comparison as stage 3a: ridge vs RBF kernel ridge predicting V2, V3 and V4 from V1.
Split: the official vim-1 split (1,750 training images, 120 validation images averaged over 13
repeats) is used as train/test. All hyperparameters are selected by 5-fold CV inside the 1,750
training images with the same grids as stage 3a. Voxels with any missing value are dropped.
Gain uncertainty: bootstrap over the 120 test images (B = 1000).
Outputs: outputs_nsd/vim1_replication.{json,md}
Usage: python scripts/nsd/06_vim1_replication.py
"""
import importlib.util, os, sys
import numpy as np
import h5py
from common import ALPHAS, OUT, ROOT, Standardizer, RidgeSVD, colwise_r, kfold, save_json

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("hier", os.path.join(HERE, "03_hierarchy_and_scaling.py"))
H = importlib.util.module_from_spec(spec); spec.loader.exec_module(H)
PATH = os.path.join(ROOT, "data", "vim1", "S1", "EstimatedResponses.mat")
ROI = {"V1": 1, "V2": 2, "V3": 3, "V4": 6}
B = 1000


def load(subj):
    with h5py.File(PATH, "r") as f:
        tr = np.array(f[f"dataTrn{subj}"], dtype=np.float64)
        va = np.array(f[f"dataVal{subj}"], dtype=np.float64)
        roi = np.array(f[f"roi{subj}"]).ravel().astype(int)
    if tr.shape[0] != 1750:
        tr, va = tr.T, va.T
    assert tr.shape[0] == 1750 and va.shape[0] == 120, (tr.shape, va.shape)
    X = np.vstack([tr, va])
    ok = np.isfinite(X).all(0)
    return {a: X[:, (roi == c) & ok] for a, c in ROI.items()}, {a: int(((roi == c) & ~ok).sum()) for a, c in ROI.items()}


def select_and_predict(X, Y, tr, te):
    folds = list(kfold(len(tr)))
    rs = np.zeros((len(folds), len(ALPHAS)))
    ks = np.zeros((len(folds), len(H.KRR_GAMMA_MULT), len(H.KRR_ALPHAS)))
    for f, (fi, vi) in enumerate(folds):
        sx, sy = Standardizer().fit(X[tr][fi]), Standardizer().fit(Y[tr][fi])
        Xf, Xv, Yf, Yv = sx(X[tr][fi]), sx(X[tr][vi]), sy(Y[tr][fi]), sy(Y[tr][vi])
        m = RidgeSVD().fit(Xf, Yf)
        for a, al in enumerate(ALPHAS):
            rs[f, a] = colwise_r(Yv, m.predict(Xv, al)).mean()
        ym, g0 = Yf.mean(0, keepdims=True), H.median_gamma(Xf)
        for gi, gm in enumerate(H.KRR_GAMMA_MULT):
            lam, Q = np.linalg.eigh(np.exp(-g0 * gm * H.sqdist(Xf, Xf)))
            KvQ = np.exp(-g0 * gm * H.sqdist(Xv, Xf)) @ Q
            QtY = Q.T @ (Yf - ym)
            for ai, al in enumerate(H.KRR_ALPHAS):
                ks[f, gi, ai] = colwise_r(Yv, KvQ @ (QtY / (lam + al)[:, None]) + ym).mean()
    sx, sy = Standardizer().fit(X[tr]), Standardizer().fit(Y[tr])
    Xf, Xte, Yf, Yte = sx(X[tr]), sx(X[te]), sy(Y[tr]), sy(Y[te])
    a_r = float(ALPHAS[int(rs.mean(0).argmax())])
    Pr = RidgeSVD().fit(Xf, Yf).predict(Xte, a_r)
    mean = ks.mean(0)
    gi, ai = np.unravel_index(int(mean.argmax()), mean.shape)
    gm, a_k = H.KRR_GAMMA_MULT[gi], float(H.KRR_ALPHAS[ai])
    g = H.median_gamma(Xf) * gm
    lam, Q = np.linalg.eigh(np.exp(-g * H.sqdist(Xf, Xf)))
    ym = Yf.mean(0, keepdims=True)
    Pk = np.exp(-g * H.sqdist(Xte, Xf)) @ (Q @ ((Q.T @ (Yf - ym)) / (lam + a_k)[:, None])) + ym
    edge = bool(gi in (0, len(H.KRR_GAMMA_MULT) - 1) or ai in (0, len(H.KRR_ALPHAS) - 1))
    return Yte, Pr, Pk, {"ridge_alpha": a_r, "krr_gamma_mult": gm, "krr_alpha": a_k, "krr_at_edge": edge}


def main():
    rng = np.random.default_rng(0)
    res = {"dataset": "vim-1", "split": "official 1750 train / 120 val", "bootstrap_B": B, "subjects": {}}
    tr, te = np.arange(1750), np.arange(1750, 1870)
    for subj in ("S1", "S2"):
        d, dropped = load(subj)
        res["subjects"][subj] = {"n_voxels": {a: int(v.shape[1]) for a, v in d.items()},
                                 "dropped_nan_voxels": dropped, "targets": {}}
        for t in ("V2", "V3", "V4"):
            Yte, Pr, Pk, hp = select_and_predict(d["V1"], d[t], tr, te)
            rr, rk = colwise_r(Yte, Pr), colwise_r(Yte, Pk)
            boot = np.empty(B)
            for b in range(B):
                i = rng.integers(0, len(Yte), len(Yte))
                boot[b] = (colwise_r(Yte[i], Pk[i]) - colwise_r(Yte[i], Pr[i])).mean()
            lo, hi = np.percentile(boot, [2.5, 97.5])
            res["subjects"][subj]["targets"][t] = {"r_ridge": float(rr.mean()), "r_krr": float(rk.mean()),
                                                   "gain": float((rk - rr).mean()), "ci95": [float(lo), float(hi)], **hp}
            print(f"  vim1 {subj} V1->{t}: ridge={rr.mean():.4f} krr={rk.mean():.4f} "
                  f"gain={(rk - rr).mean():+.4f} [{lo:+.4f},{hi:+.4f}] edge={hp['krr_at_edge']}", flush=True)
    save_json(res, os.path.join(OUT, "vim1_replication.json"))
    L = ["# Replication on vim-1", "", "Official split (1,750 train / 120 test). Bootstrap 95% CI over test images.", "",
         "| Subject | Target | Ridge r | Kernel r | Gain | 95% CI | Voxels (V1/target) |", "|---|---|---|---|---|---|---|"]
    for subj, v in res["subjects"].items():
        for t, x in v["targets"].items():
            L.append(f"| {subj} | V1→{t} | {x['r_ridge']:.3f} | {x['r_krr']:.3f} | {x['gain']:+.4f} | "
                     f"[{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}] | {v['n_voxels']['V1']}/{v['n_voxels'][t]} |")
    open(os.path.join(OUT, "vim1_replication.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
