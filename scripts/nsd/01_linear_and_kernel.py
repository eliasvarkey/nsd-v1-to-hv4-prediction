"""Stage 1: linear and kernel models predicting hV4 from V1, per NSD subject.

Models (all hyperparameters chosen by 5-fold CV inside the training images only):
  ridge     : V1 -> hV4 ridge, alpha selected
  rrr       : reduced-rank ridge, alpha and rank selected jointly (communication-subspace style)
  krr_rbf   : kernel ridge with an RBF kernel, alpha and kernel width selected
  composed  : V1 -> V2 -> V3 -> hV4 chain of ridge maps, each stage trained on *measured*
              responses of its input area; at test time only V1 is used. The chain is itself a
              single linear map (checked numerically below), so it tests the value of
              intermediate supervision, not extra information in V2/V3.
Selection criterion: mean per-vertex Pearson r on the CV validation folds.
Outputs go to outputs_nsd/subjXX/stage1/.
Usage: python scripts/nsd/01_linear_and_kernel.py [subject numbers...] [--skip-krr]
"""
import os, sys, time
import numpy as np
from common import (ALPHAS, RANKS, Standardizer, RidgeSVD, colwise_r, get_split, kfold,
                    load_subject, save_json, subj_dir, SUBJECTS)

KRR_ALPHAS = np.logspace(-2, 3, 11)
KRR_GAMMA_MULT = [0.0625, 0.125, 0.25, 0.5, 1.0]


def select_ridge(X, Y):
    scores = np.zeros((5, len(ALPHAS)))
    for f, (fi, vi) in enumerate(kfold(len(X))):
        sx, sy = Standardizer().fit(X[fi]), Standardizer().fit(Y[fi])
        m = RidgeSVD().fit(sx(X[fi]), sy(Y[fi]))
        for a, alpha in enumerate(ALPHAS):
            scores[f, a] = colwise_r(sy(Y[vi]), m.predict(sx(X[vi]), alpha)).mean()
    best = int(scores.mean(0).argmax())
    return float(ALPHAS[best]), scores


def fit_ridge(Xtr, Ytr, alpha):
    sx, sy = Standardizer().fit(Xtr), Standardizer().fit(Ytr)
    m = RidgeSVD().fit(sx(Xtr), sy(Ytr))
    W = m.coef(alpha)
    # returns a function mapping raw X -> standardized-Y-space predictions, plus pieces
    return sx, sy, m, W


def rrr_project(m, Xs_fit, W):
    Yhat = (Xs_fit - m.xm) @ W
    _, _, Vt = np.linalg.svd(Yhat, full_matrices=False)
    return Vt


def select_rrr(X, Y):
    ranks = [r for r in RANKS if r < Y.shape[1]]
    scores = np.zeros((5, len(ALPHAS), len(ranks)))
    for f, (fi, vi) in enumerate(kfold(len(X))):
        sx, sy = Standardizer().fit(X[fi]), Standardizer().fit(Y[fi])
        Xf, Xv, Yv = sx(X[fi]), sx(X[vi]), sy(Y[vi])
        m = RidgeSVD().fit(Xf, sy(Y[fi]))
        for a, alpha in enumerate(ALPHAS):
            W = m.coef(alpha)
            Vt = rrr_project(m, Xf, W)
            Pv = (Xv - m.xm) @ W
            for k, r in enumerate(ranks):
                Pr = (Pv @ Vt[:r].T) @ Vt[:r] + m.ym
                scores[f, a, k] = colwise_r(Yv, Pr).mean()
    mean = scores.mean(0)
    a, k = np.unravel_index(int(mean.argmax()), mean.shape)
    return float(ALPHAS[a]), int(ranks[k]), ranks, scores


def sqdist(A, B):
    return np.maximum((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T, 0.0)


def median_gamma(X, seed=0):
    idx = np.random.default_rng(seed).choice(len(X), size=min(len(X), 1000), replace=False)
    d2 = sqdist(X[idx], X[idx])
    return 1.0 / float(np.median(d2[np.triu_indices(len(idx), 1)]))


def krr_fit_eig(Xf, gamma):
    K = np.exp(-gamma * sqdist(Xf, Xf))
    lam, Q = np.linalg.eigh(K)
    return lam, Q


def select_krr(X, Y):
    scores = np.zeros((5, len(KRR_GAMMA_MULT), len(KRR_ALPHAS)))
    for f, (fi, vi) in enumerate(kfold(len(X))):
        sx, sy = Standardizer().fit(X[fi]), Standardizer().fit(Y[fi])
        Xf, Xv, Yf, Yv = sx(X[fi]), sx(X[vi]), sy(Y[fi]), sy(Y[vi])
        ym = Yf.mean(0, keepdims=True)
        g0 = median_gamma(Xf)
        for gi, gm in enumerate(KRR_GAMMA_MULT):
            lam, Q = krr_fit_eig(Xf, g0 * gm)
            QtY = Q.T @ (Yf - ym)
            Kvf = np.exp(-g0 * gm * sqdist(Xv, Xf))
            KvQ = Kvf @ Q
            for ai, alpha in enumerate(KRR_ALPHAS):
                P = KvQ @ (QtY / (lam + alpha)[:, None]) + ym
                scores[f, gi, ai] = colwise_r(Yv, P).mean()
        print(f"    krr fold {f + 1}/5 done", flush=True)
    mean = scores.mean(0)
    gi, ai = np.unravel_index(int(mean.argmax()), mean.shape)
    return float(KRR_GAMMA_MULT[gi]), float(KRR_ALPHAS[ai]), scores


def run_subject(s, skip_krr=False):
    t0 = time.time()
    d = load_subject(s)
    n = len(d["V1"])
    tr, te = get_split(s, n)
    out = os.path.join(subj_dir(s), "stage1")
    os.makedirs(out, exist_ok=True)
    X, Y = d["V1"], d["hV4"]
    sy_all = Standardizer().fit(Y[tr])
    Yte = sy_all(Y[te])
    res = {"subject": s, "n_train": int(tr.size), "n_test": int(te.size),
           "n_vertices": {a: int(d[a].shape[1]) for a in d}}
    preds = {}

    # ridge
    alpha, curve = select_ridge(X[tr], Y[tr])
    sx, sy, m, W = fit_ridge(X[tr], Y[tr], alpha)
    preds["ridge"] = m.predict(sx(X[te]), alpha, W)
    res["ridge"] = {"alpha": alpha, "alpha_at_grid_edge": alpha in (ALPHAS[0], ALPHAS[-1]),
                    "cv_mean_r": curve.mean(0).tolist()}
    print(f"  subj{s:02d} ridge alpha={alpha:.3g}", flush=True)

    # reduced-rank ridge
    a_rrr, r_rrr, ranks, sc = select_rrr(X[tr], Y[tr])
    sx, sy, m, W = fit_ridge(X[tr], Y[tr], a_rrr)
    Vt = rrr_project(m, sx(X[tr]), W)
    preds["rrr"] = ((sx(X[te]) - m.xm) @ W @ Vt[:r_rrr].T) @ Vt[:r_rrr] + m.ym
    res["rrr"] = {"alpha": a_rrr, "rank": r_rrr, "ranks": ranks,
                  "cv_mean_r": sc.mean(0).tolist()}
    print(f"  subj{s:02d} rrr alpha={a_rrr:.3g} rank={r_rrr}", flush=True)

    # composed chain V1 -> V2 -> V3 -> hV4 (each stage trained on measured inputs)
    chain, Ws = ["V1", "V2", "V3", "hV4"], []
    stage_info = []
    for src, dst in zip(chain[:-1], chain[1:]):
        a_c, _ = select_ridge(d[src][tr], d[dst][tr])
        sxc, syc, mc, Wc = fit_ridge(d[src][tr], d[dst][tr], a_c)
        Ws.append((sxc, syc, mc, Wc))
        stage_info.append({"from": src, "to": dst, "alpha": a_c})
    def chain_fn(Z):
        for sxc, syc, mc, Wc in Ws:
            Z = mc.predict(sxc(Z), None, Wc) * syc.sd + syc.mu   # next area, raw units
        return Z
    preds["composed"] = sy_all(chain_fn(d["V1"][te]))
    # check that the chain is one affine map of V1: f(a)+f(b) == f(a+b)+f(0)
    a_, b_ = d["V1"][te[:20]], d["V1"][te[20:40]]
    zero = np.zeros_like(a_)
    affine_err = float(np.abs(chain_fn(a_) + chain_fn(b_) - chain_fn(a_ + b_) - chain_fn(zero)).max())
    res["composed"] = {"stages": stage_info, "affine_check_max_abs_err": affine_err,
                       "note": "single affine map from V1; uses measured V2/V3 only during training"}
    print(f"  subj{s:02d} composed done", flush=True)

    # kernel ridge (RBF)
    if not skip_krr:
        gm, a_k, sc = select_krr(X[tr], Y[tr])
        sx, sy = Standardizer().fit(X[tr]), Standardizer().fit(Y[tr])
        Xf = sx(X[tr]); Yf = sy(Y[tr]); ym = Yf.mean(0, keepdims=True)
        g = median_gamma(Xf) * gm
        lam, Q = krr_fit_eig(Xf, g)
        dual = Q @ ((Q.T @ (Yf - ym)) / (lam + a_k)[:, None])
        preds["krr_rbf"] = np.exp(-g * sqdist(sx(X[te]), Xf)) @ dual + ym
        res["krr_rbf"] = {"alpha": a_k, "gamma_mult": gm, "gamma": g,
                          "cv_mean_r": sc.mean(0).tolist()}
        print(f"  subj{s:02d} krr gamma x{gm} alpha={a_k:.3g}", flush=True)

    res["test_mean_r"] = {}
    for k, P in preds.items():
        r = colwise_r(Yte, P)
        np.save(os.path.join(out, f"pred_{k}.npy"), P.astype(np.float32))
        np.save(os.path.join(out, f"r_{k}.npy"), r.astype(np.float32))
        res["test_mean_r"][k] = float(r.mean())
    res["seconds"] = round(time.time() - t0, 1)
    save_json(res, os.path.join(out, "results.json"))
    print(f"subj{s:02d} test mean r: " +
          ", ".join(f"{k}={v:.4f}" for k, v in res["test_mean_r"].items()) +
          f"  ({res['seconds']}s)", flush=True)


if __name__ == "__main__":
    subs = [int(a) for a in sys.argv[1:] if a.isdigit()] or SUBJECTS
    for s in subs:
        run_subject(s, skip_krr="--skip-krr" in sys.argv)
