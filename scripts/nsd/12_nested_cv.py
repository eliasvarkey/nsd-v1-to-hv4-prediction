"""Stage 12: confirmatory nested (outer) cross-validation of the main V1 -> hV4 result.

Why: the ridge, kernel and network search grids were refined after test scores from the fixed
80/20 split had been seen. This stage re-tests the main comparison (kernel ridge minus finely
tuned ridge, V1 -> hV4) with every setting FROZEN in advance at the values below, and with every
image used as a test image exactly once.

Pre-specified before running (no setting may be changed after this script has produced output):
  outer split : 5 folds over all images of each subject, seed 12345 (independent of the 80/20 split)
  ridge       : 281 penalties, 10^-1 .. 10^6 (as 08_fine_ridge_check.py), 5-fold inner CV
  kernel ridge: RBF, gamma multipliers and penalties exactly as 03_hierarchy_and_scaling.py,
                5-fold inner CV, median-distance gamma
  outcome     : per subject, mean over the 5 outer folds of (kernel r - fine ridge r), averaged
                over hV4 vertices; group test = exact sign-flip test over the 8 subjects
All selection happens inside each outer training set; the outer test fold is used once.

Outputs: outputs_nsd/nested_cv/subjXX_foldK.json (resumable), outputs_nsd/nested_cv.{json,md}
Usage:  python scripts/nsd/12_nested_cv.py            (full run, all 8 subjects)
        python scripts/nsd/12_nested_cv.py --smoke    (quick test: 800 images of subject 1)
"""
import importlib.util, json, os, sys, time
import numpy as np
import common
from common import OUT, SUBJECTS, colwise_r, kfold, load_subject, save_json

HERE = os.path.dirname(os.path.abspath(__file__))
def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fname))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
H = _load("hier", "03_hierarchy_and_scaling.py")
F = _load("fine", "08_fine_ridge_check.py")
ST = _load("stats", "04_stats.py")

# Numerical fallback (added after subject 6 crashed with "SVD did not converge"; no analysis setting changed):
# if the default LAPACK SVD fails to converge, recompute the same decomposition with the slower but
# more robust gesvd driver. The result is the same SVD; only the algorithm used to compute it differs.
_np_svd = np.linalg.svd
def _robust_svd(a, full_matrices=True, compute_uv=True, hermitian=False):
    try:
        return _np_svd(a, full_matrices=full_matrices, compute_uv=compute_uv, hermitian=hermitian)
    except np.linalg.LinAlgError:
        import scipy.linalg
        print("  (SVD fallback: gesvd)", flush=True)
        return scipy.linalg.svd(a, full_matrices=full_matrices, compute_uv=compute_uv, lapack_driver="gesvd")
np.linalg.svd = _robust_svd

OUTER_FOLDS = 5
OUTER_SEED = 12345
TARGET = "hV4"


def run_fold(d, tr, te):
    k = H.fit_eval(d["V1"], {TARGET: d[TARGET]}, tr, te)[TARGET]
    rf, _, a_f, edge_f = F.ridge_fine(d["V1"], {TARGET: d[TARGET]}, tr, te)[TARGET]
    return {"n_train": int(tr.size), "n_test": int(te.size),
            "ridge_fine": float(rf.mean()), "krr": float(k["r_krr"].mean()),
            "gain": float((k["r_krr"] - rf).mean()),
            "ridge_alpha_fine": a_f, "ridge_fine_at_edge": bool(edge_f),
            "krr_alpha": k["krr_alpha"], "krr_gamma_mult": k["krr_gamma_mult"], "krr_at_edge": k["krr_at_edge"]}


def main():
    smoke = "--smoke" in sys.argv
    odir = os.path.join(OUT, "nested_cv_smoke" if smoke else "nested_cv")
    os.makedirs(odir, exist_ok=True)
    subjects = [1] if smoke else SUBJECTS
    per = {}
    for s in subjects:
        d = load_subject(s)
        if smoke:
            d = {a: v[:800] for a, v in d.items()}
        n = len(d["V1"])
        folds = list(kfold(n, OUTER_FOLDS, seed=OUTER_SEED))
        if smoke:
            folds = folds[:2]
        runs = []
        for k, (tr, te) in enumerate(folds):
            path = os.path.join(odir, f"subj{s:02d}_fold{k}.json")
            if os.path.exists(path):
                runs.append(json.load(open(path))); continue
            t0 = time.time()
            r = run_fold(d, tr, te)
            r["seconds"] = round(time.time() - t0)
            save_json(r, path); runs.append(r)
            print(f"subj{s:02d} fold {k + 1}/{len(folds)}: ridge {r['ridge_fine']:.4f} krr {r['krr']:.4f} "
                  f"gain {r['gain']:+.4f} ({r['seconds']}s)", flush=True)
        per[s] = {"folds": runs, "gain": float(np.mean([r["gain"] for r in runs])),
                  "ridge_fine": float(np.mean([r["ridge_fine"] for r in runs])),
                  "krr": float(np.mean([r["krr"] for r in runs])),
                  "folds_positive": int(sum(r["gain"] > 0 for r in runs))}
        print(f"subj{s:02d}: mean gain {per[s]['gain']:+.4f} ({per[s]['folds_positive']}/{len(runs)} folds positive)", flush=True)
    g = np.array([per[s]["gain"] for s in subjects])
    summ = {"mean_gain": float(g.mean()), "sem": float(g.std(ddof=1) / np.sqrt(g.size)) if g.size > 1 else None,
            "subjects_positive": int((g > 0).sum()), "n": int(g.size),
            "signflip_p": ST.signflip_p(g) if g.size > 1 else None,
            "mean_ridge_fine": float(np.mean([per[s]["ridge_fine"] for s in subjects])),
            "mean_krr": float(np.mean([per[s]["krr"] for s in subjects])),
            "edge_hits": [f"subj{s:02d} fold{k}" for s in subjects for k, r in enumerate(per[s]["folds"])
                          if r["krr_at_edge"] or r["ridge_fine_at_edge"]]}
    tag = "_smoke" if smoke else ""
    save_json({"outer_folds": OUTER_FOLDS, "outer_seed": OUTER_SEED, "per_subject": per, "summary": summ},
              os.path.join(OUT, f"nested_cv{tag}.json"))
    L = ["# Nested cross-validation, V1 -> hV4 (settings frozen in advance)", "",
         f"Mean gain (kernel - fine ridge): {summ['mean_gain']:+.4f}"
         + (f" ± {summ['sem']:.4f} SEM" if summ["sem"] else ""),
         f"Subjects positive: {summ['subjects_positive']}/{summ['n']}"
         + (f", sign-flip p = {summ['signflip_p']:.4f}" if summ["signflip_p"] is not None else ""),
         f"Mean ridge r {summ['mean_ridge_fine']:.4f}, kernel r {summ['mean_krr']:.4f}",
         "Edge hits: " + (", ".join(summ["edge_hits"]) or "none"), ""]
    L += [f"- subj{s:02d}: gain {per[s]['gain']:+.4f}, {per[s]['folds_positive']}/{len(per[s]['folds'])} folds positive" for s in subjects]
    open(os.path.join(OUT, f"nested_cv{tag}.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
