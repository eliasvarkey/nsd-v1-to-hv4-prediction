"""Stage 8 (audit fix): re-test every kernel-vs-ridge comparison against a FINELY tuned ridge.

Why: the ridge alpha grid used so far (22 values over 7 decades, a factor of ~2.15 between
neighbours) is coarse. Kernel ridge has two hyperparameters (alpha x gamma), and for small gamma an
RBF kernel contains a scaled linear kernel, so its effective linear penalty is tuned much more
finely. In a simulation where the true V1 -> target map is exactly linear, kernel ridge "beat"
coarse ridge by about +0.0006 r, and the gap vanished (about 0.0000) once ridge used a fine grid.
So every reported gain must be re-measured against a finely tuned ridge.

What this script does (no kernel models are refit; their saved test results are reused):
  ridge is refit with 281 alphas (10^-1 .. 10^6, 0.025-decade steps), selected by the same 5-fold
  CV inside the training images, for: (a) the main V1 -> V2/V3/hV4 comparison, (b) the scaling
  subsets, (c) the global-signal-regressed data, (d) the image-residualized data, and
  (e) vim-1 (both subjects, rerun in full with the fine ridge grid).
  Then the gain (kernel - fine ridge) and the group statistics are recomputed.
Outputs: outputs_nsd/fine_ridge_check.{json,md}
Usage: python scripts/nsd/08_fine_ridge_check.py
"""
import importlib.util, json, os, sys, time
import numpy as np
import common
from common import AREAS, OUT, SUBJECTS, Standardizer, RidgeSVD, colwise_r, get_split, kfold, load_subject, save_json, subj_dir

HERE = os.path.dirname(os.path.abspath(__file__))
def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fname))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
H = _load("hier", "03_hierarchy_and_scaling.py")
ST = _load("stats", "04_stats.py")
GS = _load("gsr", "05_shared_noise_control.py")
TARGETS = ["V2", "V3", "hV4"]
FINE = np.logspace(-1, 6, 281)
B = 1000


def ridge_fine(X, Ys, tr, te, grid=FINE):
    """Fine-grid ridge, alpha chosen per target by 5-fold CV inside tr. Returns {t: (r_vec, pred, alpha, at_edge)}."""
    sc = {t: np.zeros(len(grid)) for t in Ys}
    for fi, vi in kfold(len(tr)):
        sx = Standardizer().fit(X[tr][fi])
        Xf, Xv = sx(X[tr][fi]), sx(X[tr][vi])
        xm = Xf.mean(0)
        U, s, Vt = np.linalg.svd(Xf - xm, full_matrices=False)
        XvV = (Xv - xm) @ Vt.T
        for t, Y in Ys.items():
            sy = Standardizer().fit(Y[tr][fi])
            Yf, Yv = sy(Y[tr][fi]), sy(Y[tr][vi])
            ym = Yf.mean(0, keepdims=True)
            UtY = U.T @ (Yf - ym)
            for a, al in enumerate(grid):
                sc[t][a] += colwise_r(Yv, XvV @ ((s / (s ** 2 + al))[:, None] * UtY) + ym).mean()
    sx = Standardizer().fit(X[tr])
    Xf, Xte = sx(X[tr]), sx(X[te])
    xm = Xf.mean(0)
    U, s, Vt = np.linalg.svd(Xf - xm, full_matrices=False)
    XteV = (Xte - xm) @ Vt.T
    out = {}
    for t, Y in Ys.items():
        sy = Standardizer().fit(Y[tr])
        Yf = sy(Y[tr]); ym = Yf.mean(0, keepdims=True)
        a = int(sc[t].argmax())
        P = XteV @ ((s / (s ** 2 + grid[a]))[:, None] * (U.T @ (Yf - ym))) + ym
        out[t] = (colwise_r(sy(Y[te]), P), P, float(grid[a]), a in (0, len(grid) - 1))
    return out


def boot_ci(Y, Pr, Pk, rng):
    g = ST.bootstrap_gain(Y, Pr, Pk, rng)
    return [float(np.percentile(g, 2.5)), float(np.percentile(g, 97.5))]


def group(gains):
    g = np.asarray(gains, float)
    return {"mean": float(g.mean()), "positive": int((g > 0).sum()), "n": int(g.size),
            "signflip_p": ST.signflip_p(g)}


def run_subject(s, rng, do_image):
    d = load_subject(s)
    tr, te = get_split(s, len(d["V1"]))
    sd = subj_dir(s)
    res = {"main": {}, "scaling": {}, "gsr": {}, "image": {}, "edges": []}

    # (a) main comparison: reuse saved kernel predictions
    rf = ridge_fine(d["V1"], {t: d[t] for t in TARGETS}, tr, te)
    for t in TARGETS:
        r_f, P_f, a_f, edge = rf[t]
        Pk = np.load(os.path.join(sd, "stage3a", f"pred_krr_V1to{t}.npy")).astype(np.float64)
        Pr_coarse = np.load(os.path.join(sd, "stage3a", f"pred_ridge_V1to{t}.npy")).astype(np.float64)
        Y = d[t][te]
        r_k, r_c = colwise_r(Y, Pk), colwise_r(Y, Pr_coarse)
        res["main"][t] = {"ridge_coarse": float(r_c.mean()), "ridge_fine": float(r_f.mean()), "krr": float(r_k.mean()),
                          "gain_coarse": float((r_k - r_c).mean()), "gain_fine": float((r_k - r_f).mean()),
                          "gain_fine_ci95": boot_ci(Y, P_f, Pk, rng), "alpha_fine": a_f}
        if edge: res["edges"].append(f"main {t}")
        print(f"  subj{s:02d} V1->{t}: ridge coarse={r_c.mean():.4f} fine={r_f.mean():.4f} krr={r_k.mean():.4f} "
              f"gain coarse={res['main'][t]['gain_coarse']:+.4f} fine={res['main'][t]['gain_fine']:+.4f} "
              f"CI[{res['main'][t]['gain_fine_ci95'][0]:+.4f},{res['main'][t]['gain_fine_ci95'][1]:+.4f}]", flush=True)

    # (b) scaling: same subsets as stage 3a
    meta = json.load(open(os.path.join(sd, "stage3a", "results.json")))
    for frac in H.FRACTIONS:
        gains = []
        for rep, run in enumerate(meta["scaling"][str(frac)]):
            rngs = np.random.default_rng(1000 * s + 10 * rep + int(frac * 100))
            sub = np.sort(rngs.choice(tr, size=int(round(frac * len(tr))), replace=False))
            assert sub.size == run["n_train"]
            r_f = ridge_fine(d["V1"], {"hV4": d["hV4"]}, sub, te)["hV4"][0]
            gains.append(run["krr"] - float(r_f.mean()))
        res["scaling"][str(frac)] = float(np.mean(gains))
    res["scaling"]["1.0"] = res["main"]["hV4"]["gain_fine"]
    print(f"  subj{s:02d} scaling (fine): " + ", ".join(f"{k}: {v:+.4f}" for k, v in sorted(res['scaling'].items(), key=lambda x: float(x[0]))), flush=True)

    # (c) global signal regression
    clean, _ = GS.global_signal_regress(d, tr)
    rf = ridge_fine(clean["V1"], {t: clean[t] for t in TARGETS}, tr, te)
    for t in TARGETS:
        r_k = np.load(os.path.join(sd, "stage5_gsr", f"r_krr_V1to{t}.npy")).astype(np.float64)
        res["gsr"][t] = {"ridge_fine": float(rf[t][0].mean()), "krr": float(r_k.mean()),
                         "gain_fine": float((r_k - rf[t][0]).mean())}
    print(f"  subj{s:02d} GSR gain (fine): " + ", ".join(f"{t} {res['gsr'][t]['gain_fine']:+.4f}" for t in TARGETS), flush=True)

    # (d) image-residualized data (recompute residuals exactly as stage 7)
    if do_image:
        IC = _load("img", "07_image_control.py")
        feats = np.load(os.path.join(common.DATA, f"subj{s:02d}", "image_features.npz"))
        raw = np.hstack([feats["conv5_pool3"], feats["fc6"]]).astype(np.float64)
        mu, W = IC.pca_fit(raw[tr], IC.N_PC)
        F = (raw - mu) @ W
        cl = {a: IC.residualize(F, d[a], tr, te)[0] for a in AREAS}
        rf = ridge_fine(cl["V1"], {t: cl[t] for t in TARGETS}, tr, te)
        rc = ridge_fine(cl["V1"], {t: cl[t] for t in TARGETS}, tr, te, grid=common.ALPHAS)   # coarse, as in stage 7
        for t in TARGETS:
            g_old = np.load(os.path.join(sd, "stage7_image", f"gain_V1to{t}.npy")).astype(np.float64)
            r_k = g_old + rc[t][0]                     # recover kernel r from the saved gain
            res["image"][t] = {"ridge_fine": float(rf[t][0].mean()), "krr": float(r_k.mean()),
                               "gain_coarse_check": float(g_old.mean()), "gain_fine": float((r_k - rf[t][0]).mean())}
        print(f"  subj{s:02d} image-removed gain (fine): " + ", ".join(f"{t} {res['image'][t]['gain_fine']:+.4f}" for t in TARGETS), flush=True)
    return res


def main():
    rng = np.random.default_rng(0)
    do_image = all(os.path.exists(os.path.join(subj_dir(s), "stage7_image", "results.json")) for s in SUBJECTS)
    per = {}
    for s in SUBJECTS:
        t0 = time.time()
        per[s] = run_subject(s, rng, do_image)
        print(f"subj{s:02d} done ({time.time() - t0:.0f}s)", flush=True)
    summ = {"main": {}, "gsr": {}, "image": {}, "trends": {}}
    for t in TARGETS:
        summ["main"][t] = {"coarse": group([per[s]["main"][t]["gain_coarse"] for s in SUBJECTS]),
                           "fine": group([per[s]["main"][t]["gain_fine"] for s in SUBJECTS]),
                           "subjects_ci_above_0": int(sum(per[s]["main"][t]["gain_fine_ci95"][0] > 0 for s in SUBJECTS))}
        summ["gsr"][t] = group([per[s]["gsr"][t]["gain_fine"] for s in SUBJECTS])
        if do_image:
            summ["image"][t] = group([per[s]["image"][t]["gain_fine"] for s in SUBJECTS])
    pos = np.arange(3)
    for key in ("main", "gsr") + (("image",) if do_image else ()):
        slopes = [float(np.polyfit(pos, [per[s][key][t]["gain_fine"] for t in TARGETS], 1)[0]) for s in SUBJECTS]
        mono = sum(int(np.all(np.diff([per[s][key][t]["gain_fine"] for t in TARGETS]) > 0)) for s in SUBJECTS)
        summ["trends"][f"hierarchy_{key}"] = {"mean_slope": float(np.mean(slopes)), "signflip_p": ST.signflip_p(slopes), "monotonic": mono}
    fr = sorted(per[1]["scaling"], key=float)
    slopes = [float(np.polyfit(np.log2([float(f) for f in fr]), [per[s]["scaling"][f] for f in fr], 1)[0]) for s in SUBJECTS]
    summ["trends"]["scaling"] = {"mean_gain_by_fraction": {f: float(np.mean([per[s]["scaling"][f] for s in SUBJECTS])) for f in fr},
                                 "mean_slope": float(np.mean(slopes)), "signflip_p": ST.signflip_p(slopes)}

    # (e) vim-1 rerun with the fine ridge grid
    V = _load("vim", "06_vim1_replication.py")
    V.ALPHAS = FINE
    vres = {}
    tr, te = np.arange(1750), np.arange(1750, 1870)
    for subj in ("S1", "S2"):
        dv, _ = V.load(subj)
        vres[subj] = {}
        for t in ("V2", "V3", "V4"):
            Yte, Pr, Pk, hp = V.select_and_predict(dv["V1"], dv[t], tr, te)
            g = (colwise_r(Yte, Pk) - colwise_r(Yte, Pr)).mean()
            vres[subj][t] = {"gain_fine": float(g), "ci95": boot_ci(Yte, Pr, Pk, rng), **hp}
            print(f"  vim1 {subj} V1->{t}: gain (fine ridge) {g:+.4f} CI[{vres[subj][t]['ci95'][0]:+.4f},{vres[subj][t]['ci95'][1]:+.4f}]", flush=True)
    save_json({"fine_grid": FINE, "per_subject": per, "summary": summ, "vim1": vres,
               "edges": {s: per[s]["edges"] for s in SUBJECTS if per[s]["edges"]}},
              os.path.join(OUT, "fine_ridge_check.json"))

    L = ["# Audit: kernel ridge vs FINELY tuned ridge", "",
         "Ridge refit with 281 alphas (0.025-decade steps), selected by 5-fold CV inside training images.", "",
         "| Comparison | Target | Gain vs coarse ridge | Gain vs fine ridge | Subjects > 0 (fine) | Sign-flip p (fine) |",
         "|---|---|---|---|---|---|"]
    for t in TARGETS:
        m = summ["main"][t]
        L.append(f"| main | V1→{t} | {m['coarse']['mean']:+.4f} | {m['fine']['mean']:+.4f} | {m['fine']['positive']}/8 | {m['fine']['signflip_p']:.4f} |")
    for key in ("gsr",) + (("image",) if do_image else ()):
        for t in TARGETS:
            g = summ[key][t]
            L.append(f"| {key} | V1→{t} | | {g['mean']:+.4f} | {g['positive']}/8 | {g['signflip_p']:.4f} |")
    L += ["", "## Trends (fine ridge)", ""]
    for k, v in summ["trends"].items():
        extra = f", monotonic {v['monotonic']}/8" if "monotonic" in v else ""
        L.append(f"- **{k}**: mean slope {v['mean_slope']:+.5f}, sign-flip p = {v['signflip_p']:.4f}{extra}")
    L.append("- scaling mean gain: " + ", ".join(f"{float(f):.0%}: {x:+.4f}" for f, x in summ["trends"]["scaling"]["mean_gain_by_fraction"].items()))
    L += ["", "## vim-1 (fine ridge)", ""]
    for subj, v in vres.items():
        L.append(f"- {subj}: " + ", ".join(f"V1→{t} {x['gain_fine']:+.4f} [{x['ci95'][0]:+.4f},{x['ci95'][1]:+.4f}]" for t, x in v.items()))
    edges = {s: per[s]["edges"] for s in SUBJECTS if per[s]["edges"]}
    L += ["", "## Fine-grid edge hits", ""] + ([f"- subj{s:02d}: {e}" for s, e in edges.items()] or ["- none"])
    open(os.path.join(OUT, "fine_ridge_check.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
