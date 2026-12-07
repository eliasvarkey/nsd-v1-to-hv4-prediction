"""Stage 10: grid-resolution simulation (documents the pitfall behind 08_fine_ridge_check.py).

Question: when the true V1 -> target map is EXACTLY linear, can RBF kernel ridge still appear to beat
ridge, just because ridge's penalty grid is coarse?
Design: synthetic data with correlated inputs, a linear ground truth and noise.
  X  = Z @ A + E_x   (n images x P input "vertices"; Z has K latent factors, so inputs are correlated)
  Y  = X_std @ W + E_y   (Q target "vertices"; W = B @ C has rank R, i.e. a linear communication subspace)
  The noise level is set so that ridge reaches a test r of roughly 0.6, similar to V1 -> hV4 in NSD.
Pipeline: exactly the models, grids and 5-fold CV used for the real data:
  ridge (coarse) and RBF kernel ridge: 03_hierarchy_and_scaling.fit_eval (22-value ridge grid; 11 x 17 kernel grid)
  ridge (fine): same CV, 281 alphas (10^-1..10^6, 0.025-decade steps), as in 08_fine_ridge_check.ridge_fine
Split: 80/20 random split; the test set is scored once. REPEATS independent datasets (different seeds).
Output: outputs_nsd/grid_simulation.{json,md}
Usage: python scripts/nsd/10_grid_simulation.py [out_dir]
"""
import importlib.util, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import Standardizer, colwise_r, kfold, save_json

spec = importlib.util.spec_from_file_location("hier", os.path.join(HERE, "03_hierarchy_and_scaling.py"))
H = importlib.util.module_from_spec(spec); spec.loader.exec_module(H)

N, P, Q, K, R = 3000, 400, 150, 40, 20
NOISE_Y = 1.0
REPEATS = 5
FINE = np.logspace(-1, 6, 281)


def ridge_fine(X, Y, tr, te, grid=FINE):
    """Same procedure as 08_fine_ridge_check.ridge_fine (one target set)."""
    sc = np.zeros(len(grid))
    for fi, vi in kfold(len(tr)):
        sx = Standardizer().fit(X[tr][fi]); Xf, Xv = sx(X[tr][fi]), sx(X[tr][vi])
        xm = Xf.mean(0); U, s, Vt = np.linalg.svd(Xf - xm, full_matrices=False); XvV = (Xv - xm) @ Vt.T
        sy = Standardizer().fit(Y[tr][fi]); Yf, Yv = sy(Y[tr][fi]), sy(Y[tr][vi])
        ym = Yf.mean(0, keepdims=True); UtY = U.T @ (Yf - ym)
        for a, al in enumerate(grid):
            sc[a] += colwise_r(Yv, XvV @ ((s / (s ** 2 + al))[:, None] * UtY) + ym).mean()
    sx = Standardizer().fit(X[tr]); Xf, Xte = sx(X[tr]), sx(X[te])
    xm = Xf.mean(0); U, s, Vt = np.linalg.svd(Xf - xm, full_matrices=False)
    sy = Standardizer().fit(Y[tr]); Yf = sy(Y[tr]); ym = Yf.mean(0, keepdims=True)
    a = int(sc.argmax())
    Pr = ((Xte - xm) @ Vt.T) @ ((s / (s ** 2 + grid[a]))[:, None] * (U.T @ (Yf - ym))) + ym
    return colwise_r(sy(Y[te]), Pr), float(grid[a]), a in (0, len(grid) - 1)


def make_data(seed):
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((N, K)); A = rng.standard_normal((K, P)) / np.sqrt(K)
    X = Z @ A + 0.7 * rng.standard_normal((N, P))
    Xs = (X - X.mean(0)) / X.std(0)
    W = (rng.standard_normal((P, R)) @ rng.standard_normal((R, Q))) / np.sqrt(P * R)
    S = Xs @ W
    Y = S / S.std(0) + NOISE_Y * rng.standard_normal((N, Q))
    return X, Y


def main(out_dir):
    rows = []
    for rep in range(REPEATS):
        t0 = time.time()
        X, Y = make_data(seed=100 + rep)
        perm = np.random.default_rng(rep).permutation(N)
        te, tr = np.sort(perm[: N // 5]), np.sort(perm[N // 5:])
        v = H.fit_eval(X, {"Y": Y}, tr, te)["Y"]
        r_f, a_f, edge_f = ridge_fine(X, Y, tr, te)
        row = {"seed": 100 + rep, "ridge_coarse": float(v["r_ridge"].mean()), "ridge_fine": float(r_f.mean()),
               "krr": float(v["r_krr"].mean()), "gain_vs_coarse": float(np.mean(v["r_krr"] - v["r_ridge"])),
               "gain_vs_fine": float(np.mean(v["r_krr"] - r_f)), "ridge_coarse_alpha": v["ridge_alpha"],
               "ridge_fine_alpha": a_f, "ridge_fine_at_edge": bool(edge_f), "krr_gamma_mult": v["krr_gamma_mult"],
               "krr_alpha": v["krr_alpha"], "krr_at_edge": v["krr_at_edge"], "seconds": round(time.time() - t0, 1)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    g_c = [r["gain_vs_coarse"] for r in rows]; g_f = [r["gain_vs_fine"] for r in rows]
    sem = lambda x: float(np.std(x, ddof=1) / np.sqrt(len(x)))
    res = {"design": {"n_images": N, "n_inputs": P, "n_targets": Q, "input_latent_factors": K,
                      "true_map_rank": R, "target_noise_sd": NOISE_Y, "repeats": REPEATS,
                      "split": "80/20 random", "cv": "5-fold within training images"},
           "runs": rows,
           "summary": {"ridge_r_fine_mean": float(np.mean([r["ridge_fine"] for r in rows])),
                       "gain_vs_coarse_mean": float(np.mean(g_c)), "gain_vs_coarse_sem": sem(g_c),
                       "gain_vs_coarse_positive": int(sum(x > 0 for x in g_c)),
                       "gain_vs_fine_mean": float(np.mean(g_f)), "gain_vs_fine_sem": sem(g_f),
                       "gain_vs_fine_positive": int(sum(x > 0 for x in g_f))}}
    os.makedirs(out_dir, exist_ok=True)
    save_json(res, os.path.join(out_dir, "grid_simulation.json"))
    s = res["summary"]
    md = ["# Grid-resolution simulation (true map exactly linear)", "",
          f"{REPEATS} synthetic datasets: {N} images, {P} inputs, {Q} targets, linear ground truth of rank {R}.", "",
          "| Seed | Ridge r (fine) | Kernel - coarse ridge | Kernel - fine ridge |", "|---|---|---|---|"]
    md += [f"| {r['seed']} | {r['ridge_fine']:.3f} | {r['gain_vs_coarse']:+.4f} | {r['gain_vs_fine']:+.4f} |" for r in rows]
    md += ["", f"- Mean gain vs coarse ridge: {s['gain_vs_coarse_mean']:+.4f} ± {s['gain_vs_coarse_sem']:.4f} ({s['gain_vs_coarse_positive']}/{REPEATS} > 0)",
           f"- Mean gain vs fine ridge: {s['gain_vs_fine_mean']:+.4f} ± {s['gain_vs_fine_sem']:.4f} ({s['gain_vs_fine_positive']}/{REPEATS} > 0)"]
    open(os.path.join(out_dir, "grid_simulation.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(H.__dict__.get("OUT", os.path.join(HERE, "..", "..", "outputs_nsd"))))
