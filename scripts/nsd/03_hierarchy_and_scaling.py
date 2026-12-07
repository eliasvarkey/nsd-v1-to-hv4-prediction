"""Stage 3a: hierarchy gradient and data-scaling curve (ridge vs RBF kernel ridge).

Hierarchy: predict V2, V3 and hV4 from V1 with ridge and with RBF kernel ridge. The kernel
eigendecomposition depends only on V1, so all three targets share it.
Scaling: for training-set fractions 10/25/50/100% (3 random subsets each, below 100%), select
hyperparameters by 5-fold CV inside the subset and evaluate on the same held-out test images.
All selection happens inside training images; test images are used only for final scoring.
Outputs: outputs_nsd/subjXX/stage3a/results.json and per-vertex r arrays.
Usage: python scripts/nsd/03_hierarchy_and_scaling.py [subjects...] [--skip-scaling]
"""
import os, sys, time
import numpy as np
from common import (ALPHAS, Standardizer, RidgeSVD, colwise_r, get_split, kfold, load_subject,
                    save_json, subj_dir, SUBJECTS)

TARGETS = ["V2", "V3", "hV4"]
# alpha grid extended down (revision 2): V1->V2 picked the smallest gamma together with alpha = 1e-3, the old floor
KRR_ALPHAS = np.logspace(-5, 3, 17)
# grid extended downward (revision): several V1->V2/V3 fits hit the 0.0078125 edge in the first run
KRR_GAMMA_MULT = [0.0009765625, 0.001953125, 0.00390625, 0.0078125, 0.015625, 0.03125, 0.0625, 0.125, 0.25, 0.5, 1.0]  # upper end added: a 10% scaling run hit 0.25
FRACTIONS = [0.1, 0.25, 0.5]
REPEATS = 3


def sqdist(A, B):
    return np.maximum((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T, 0.0)


def median_gamma(X):
    idx = np.random.default_rng(0).choice(len(X), size=min(len(X), 1000), replace=False)
    d2 = sqdist(X[idx], X[idx])
    return 1.0 / float(np.median(d2[np.triu_indices(len(idx), 1)]))


def fit_eval(X, Ys, tr, te):
    """Select ridge and KRR hyperparameters by 5-fold CV inside tr (shared across targets for the
    kernel eigendecomposition, selected separately per target), then score on te.
    Returns {target: {"ridge": r_vec, "krr": r_vec, ...hyperparams}}."""
    Xtr = X[tr]
    folds = list(kfold(len(tr)))
    ridge_sc = {t: np.zeros((len(folds), len(ALPHAS))) for t in Ys}
    krr_sc = {t: np.zeros((len(folds), len(KRR_GAMMA_MULT), len(KRR_ALPHAS))) for t in Ys}
    for f, (fi, vi) in enumerate(folds):
        sx = Standardizer().fit(Xtr[fi])
        Xf, Xv = sx(Xtr[fi]), sx(Xtr[vi])
        U, s, Vt = np.linalg.svd(Xf - Xf.mean(0), full_matrices=False)
        g0 = median_gamma(Xf)
        eig = []
        for gm in KRR_GAMMA_MULT:
            lam, Q = np.linalg.eigh(np.exp(-g0 * gm * sqdist(Xf, Xf)))
            KvQ = np.exp(-g0 * gm * sqdist(Xv, Xf)) @ Q
            eig.append((lam, Q, KvQ))
        for t, Y in Ys.items():
            sy = Standardizer().fit(Y[tr][fi])
            Yf, Yv = sy(Y[tr][fi]), sy(Y[tr][vi])
            ym = Yf.mean(0, keepdims=True)
            UtY = U.T @ (Yf - ym)
            Xvc = Xv - Xf.mean(0)
            for a, alpha in enumerate(ALPHAS):
                W = Vt.T @ ((s / (s ** 2 + alpha))[:, None] * UtY)
                ridge_sc[t][f, a] = colwise_r(Yv, Xvc @ W + ym).mean()
            for gi, (lam, Q, KvQ) in enumerate(eig):
                QtY = Q.T @ (Yf - ym)
                for ai, alpha in enumerate(KRR_ALPHAS):
                    krr_sc[t][f, gi, ai] = colwise_r(Yv, KvQ @ (QtY / (lam + alpha)[:, None]) + ym).mean()
    # final fits on all of tr
    sx = Standardizer().fit(Xtr)
    Xf, Xte = sx(Xtr), sx(X[te])
    g0 = median_gamma(Xf)
    out, eig_cache = {}, {}
    for t, Y in Ys.items():
        sy = Standardizer().fit(Y[tr])
        Yf, Yte = sy(Y[tr]), sy(Y[te])
        ym = Yf.mean(0, keepdims=True)
        a_r = float(ALPHAS[int(ridge_sc[t].mean(0).argmax())])
        m = RidgeSVD().fit(Xf, Yf)
        r_ridge = colwise_r(Yte, m.predict(Xte, a_r))
        mean = krr_sc[t].mean(0)
        gi, ai = np.unravel_index(int(mean.argmax()), mean.shape)
        gm, a_k = KRR_GAMMA_MULT[gi], float(KRR_ALPHAS[ai])
        if gm not in eig_cache:
            lam, Q = np.linalg.eigh(np.exp(-g0 * gm * sqdist(Xf, Xf)))
            eig_cache[gm] = (lam, Q, np.exp(-g0 * gm * sqdist(Xte, Xf)))
        lam, Q, Kte = eig_cache[gm]
        P = Kte @ (Q @ ((Q.T @ (Yf - ym)) / (lam + a_k)[:, None])) + ym
        r_krr = colwise_r(Yte, P)
        out[t] = {"r_ridge": r_ridge, "r_krr": r_krr,
                  "pred_ridge": m.predict(Xte, a_r), "pred_krr": P, "ridge_alpha": a_r, "krr_alpha": a_k,
                  "krr_gamma_mult": gm,
                  "ridge_alpha_at_edge": a_r in (ALPHAS[0], ALPHAS[-1]),
                  "krr_at_edge": bool(gi in (0, len(KRR_GAMMA_MULT) - 1) or ai in (0, len(KRR_ALPHAS) - 1))}
    return out


def run_subject(s, skip_scaling=False):
    t0 = time.time()
    d = load_subject(s)
    X = d["V1"]
    tr, te = get_split(s, len(X))
    out = os.path.join(subj_dir(s), "stage3a"); os.makedirs(out, exist_ok=True)
    res = {"subject": s, "krr_gamma_mult_grid": KRR_GAMMA_MULT, "krr_alpha_grid": KRR_ALPHAS}

    # hierarchy (full training set)
    h = fit_eval(X, {t: d[t] for t in TARGETS}, tr, te)
    res["hierarchy"] = {}
    for t, v in h.items():
        np.save(os.path.join(out, f"r_ridge_V1to{t}.npy"), v["r_ridge"].astype(np.float32))
        np.save(os.path.join(out, f"r_krr_V1to{t}.npy"), v["r_krr"].astype(np.float32))
        # test-set predictions, needed for the image-level bootstrap in 04_stats.py
        np.save(os.path.join(out, f"pred_ridge_V1to{t}.npy"), v.pop("pred_ridge").astype(np.float32))
        np.save(os.path.join(out, f"pred_krr_V1to{t}.npy"), v.pop("pred_krr").astype(np.float32))
        res["hierarchy"][t] = {k: (float(np.mean(x)) if k.startswith("r_") else x) for k, x in v.items()}
        res["hierarchy"][t]["krr_minus_ridge"] = float(np.mean(v["r_krr"] - v["r_ridge"]))
        print(f"  subj{s:02d} V1->{t}: ridge={v['r_ridge'].mean():.4f} krr={v['r_krr'].mean():.4f} "
              f"gain={np.mean(v['r_krr'] - v['r_ridge']):+.4f} (gamma x{v['krr_gamma_mult']}, "
              f"edge={v['krr_at_edge']})", flush=True)

    # scaling (hV4 target), 100% point comes from the hierarchy run
    if not skip_scaling:
        res["scaling"] = {"1.0": [{"ridge": res["hierarchy"]["hV4"]["r_ridge"],
                                   "krr": res["hierarchy"]["hV4"]["r_krr"]}]}
        for frac in FRACTIONS:
            runs = []
            for rep in range(REPEATS):
                rng = np.random.default_rng(1000 * s + 10 * rep + int(frac * 100))
                sub = np.sort(rng.choice(tr, size=int(round(frac * len(tr))), replace=False))
                v = fit_eval(X, {"hV4": d["hV4"]}, sub, te)["hV4"]
                runs.append({"ridge": float(v["r_ridge"].mean()), "krr": float(v["r_krr"].mean()),
                             "n_train": int(sub.size), "krr_gamma_mult": v["krr_gamma_mult"],
                             "krr_at_edge": v["krr_at_edge"]})
            res["scaling"][str(frac)] = runs
            g = np.mean([r["krr"] - r["ridge"] for r in runs])
            print(f"  subj{s:02d} scaling {int(frac*100)}%: gain={g:+.4f}", flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    save_json(res, os.path.join(out, "results.json"))
    print(f"subj{s:02d} stage3a done ({res['seconds']}s)", flush=True)


if __name__ == "__main__":
    subs = [int(a) for a in sys.argv[1:] if a.isdigit()] or SUBJECTS
    for s in subs:
        run_subject(s, skip_scaling="--skip-scaling" in sys.argv)
