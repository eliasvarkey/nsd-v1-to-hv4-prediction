"""Stage 11: the headroom-normalized V2 < V3 < hV4 trend, measured against the FINELY tuned ridge.

Why: the headroom share (the fraction of ridge's unexplained variance that kernel ridge recovers) was
first computed in 04_stats.py against the 22-value ("coarse") ridge. Every other number in the paper uses
the 281-value ("fine") ridge, so this script recomputes the share against the fine ridge, and checks that
the coarse-ridge share it computes along the way reproduces the one saved by 04_stats.py.

What it does (no kernel model is refit; the saved test predictions of 03_hierarchy_and_scaling.py are reused):
  1. Refits ridge on all training images with the penalty that 08_fine_ridge_check.py selected from the
     281-value alpha grid by 5-fold CV inside the training images (saved in fine_ridge_check.json), for
     V1 -> V2, V3 and hV4 in each subject, and checks that the refit reproduces the saved mean test r to
     1e-7. With --refit the cross-validated selection is repeated from scratch instead (about 30 minutes).
  2. Per subject and target: headroom share = sum(r_krr^2 - r_ridge^2) / sum(1 - r_ridge^2) over vertices
     (signed r^2), for the fine ridge and for the coarse ridge.
  3. Group level: mean share per target; per-subject slope of the share across V2, V3, hV4 and an exact
     sign-flip test on the 8 slopes; number of subjects whose share rises monotonically.
Outputs: outputs_nsd/headroom_fine.json and outputs_nsd/headroom_fine.md
Usage: python scripts/nsd/11_headroom_fine.py            (about 2 minutes; numpy only)
       python scripts/nsd/11_headroom_fine.py --refit    (repeats the alpha selection; about 30 minutes)
"""
import importlib.util, json, os, sys
import numpy as np
from common import OUT, SUBJECTS, colwise_r, get_split, load_subject, save_json, subj_dir

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fname))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


FR = _load("fine", "08_fine_ridge_check.py")
ST = _load("stats", "04_stats.py")
TARGETS = ["V2", "V3", "hV4"]


def ridge_saved_alpha(X, Ys, tr, te, alphas):
    """Same final fit as FR.ridge_fine, but with the already-selected penalty alphas[t] (no cross-validation)."""
    sx = FR.Standardizer().fit(X[tr])
    Xf, Xte = sx(X[tr]), sx(X[te])
    xm = Xf.mean(0)
    U, sv, Vt = np.linalg.svd(Xf - xm, full_matrices=False)
    XteV = (Xte - xm) @ Vt.T
    out = {}
    for t, Y in Ys.items():
        sy = FR.Standardizer().fit(Y[tr])
        Yf = sy(Y[tr]); ym = Yf.mean(0, keepdims=True)
        P = XteV @ ((sv / (sv ** 2 + alphas[t]))[:, None] * (U.T @ (Yf - ym))) + ym
        out[t] = (colwise_r(sy(Y[te]), P), P, float(alphas[t]), None)
    return out


def sq(r):
    return r * np.abs(r)          # signed r^2, as in 04_stats.py


def share(r_k, r_r):
    return float((sq(r_k) - sq(r_r)).sum() / (1 - sq(r_r)).sum())


def main():
    old = json.load(open(os.path.join(OUT, "revision_stats.json")))["per_subject"]
    saved = json.load(open(os.path.join(OUT, "fine_ridge_check.json")))["per_subject"]
    refit = "--refit" in sys.argv
    per, worst, worst_fit = {}, 0.0, 0.0
    cache = os.environ.get("HEADROOM_CACHE")      # optional: per-subject cache folder, lets a run be resumed
    if cache:
        os.makedirs(cache, exist_ok=True)
    for s in SUBJECTS:
        cf = os.path.join(cache, f"subj{s:02d}_{'refit' if refit else 'saved'}.json") if cache else None
        if cf and os.path.exists(cf):
            per[s] = json.load(open(cf))
        else:
            d = load_subject(s)
            tr, te = get_split(s, len(d["V1"]))
            sd = subj_dir(s)
            if refit:
                rf = FR.ridge_fine(d["V1"], {t: d[t] for t in TARGETS}, tr, te)
            else:
                al = {t: saved[str(s)]["main"][t]["alpha_fine"] for t in TARGETS}
                rf = ridge_saved_alpha(d["V1"], {t: d[t] for t in TARGETS}, tr, te, al)
            per[s] = {}
            for t in TARGETS:
                Y = d[t][te]
                Pk = np.load(os.path.join(sd, "stage3a", f"pred_krr_V1to{t}.npy")).astype(np.float64)
                Pc = np.load(os.path.join(sd, "stage3a", f"pred_ridge_V1to{t}.npy")).astype(np.float64)
                r_k, r_c, r_f = colwise_r(Y, Pk), colwise_r(Y, Pc), rf[t][0]
                per[s][t] = {"gain_fine": float((r_k - r_f).mean()), "gain_coarse": float((r_k - r_c).mean()),
                             "share_fine": share(r_k, r_f), "share_coarse": share(r_k, r_c),
                             "ridge_fine": float(r_f.mean()), "alpha_fine": rf[t][2],
                             "alpha_at_edge": None if rf[t][3] is None else bool(rf[t][3])}
            if cf:
                json.dump(per[s], open(cf, "w"))
        for t in TARGETS:
            worst_fit = max(worst_fit, abs(per[s][t]["ridge_fine"] - saved[str(s)]["main"][t]["ridge_fine"]))
            worst = max(worst, abs(per[s][t]["share_coarse"] - old[f"subj{s:02d}"]["hierarchy"][t]["headroom_share"]))
        print(f"subj{s:02d} " + "  ".join(
            f"{t}: share fine={100 * per[s][t]['share_fine']:.3f}% coarse={100 * per[s][t]['share_coarse']:.3f}%"
            for t in TARGETS), flush=True)
    print(f"check: largest difference between the refit fine-ridge mean r and the one saved by "
          f"08_fine_ridge_check.py = {worst_fit:.2e}", flush=True)
    print(f"check: largest difference between the coarse share recomputed here and the one in "
          f"revision_stats.json = {worst:.2e}", flush=True)

    group = {"mean_share_fine": {}, "mean_share_coarse": {}}
    for t in TARGETS:
        group["mean_share_fine"][t] = float(np.mean([per[s][t]["share_fine"] for s in SUBJECTS]))
        group["mean_share_coarse"][t] = float(np.mean([per[s][t]["share_coarse"] for s in SUBJECTS]))
    pos = np.arange(len(TARGETS))
    for key in ("share_fine", "share_coarse"):
        v = np.array([[per[s][t][key] for t in TARGETS] for s in SUBJECTS])
        slopes = [float(np.polyfit(pos, row, 1)[0]) for row in v]
        group[f"trend_{key}"] = {"slopes": slopes, "mean_slope": float(np.mean(slopes)),
                                 "subjects_monotonic": int(sum(np.all(np.diff(row) > 0) for row in v)),
                                 "subjects_positive_slope": int(sum(sl > 0 for sl in slopes)),
                                 "signflip_p": ST.signflip_p(slopes)}
    save_json({"check_max_abs_diff_coarse_share": worst, "check_max_abs_diff_fine_ridge_r": worst_fit,
               "mode": "refit" if refit else "saved_alpha", "per_subject": {f"subj{s:02d}": per[s] for s in SUBJECTS},
               "group": group}, os.path.join(OUT, "headroom_fine.json"))

    L = ["# Headroom share against the finely tuned ridge", "",
         "Share of ridge's unexplained variance recovered by kernel ridge, sum(r_krr^2 - r_ridge^2) / sum(1 - r_ridge^2).", "",
         "| Target | Mean share, fine ridge | Mean share, coarse ridge (as in 04_stats.py) |", "|---|---|---|"]
    for t in TARGETS:
        L.append(f"| V1→{t} | {100 * group['mean_share_fine'][t]:.2f}% | {100 * group['mean_share_coarse'][t]:.2f}% |")
    L += ["", "## Trend across V2, V3, hV4", ""]
    for key in ("share_fine", "share_coarse"):
        g = group[f"trend_{key}"]
        L.append(f"- **{key}**: mean slope {g['mean_slope']:+.5f}, positive in {g['subjects_positive_slope']}/8 subjects, "
                 f"monotonic in {g['subjects_monotonic']}/8, sign-flip p = {g['signflip_p']:.4f}")
    L += ["", f"Check: largest difference from the coarse share saved by 04_stats.py = {worst:.2e}; "
              f"largest difference of the refit fine-ridge mean r from the one saved by 08_fine_ridge_check.py = {worst_fit:.2e}"]
    open(os.path.join(OUT, "headroom_fine.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
