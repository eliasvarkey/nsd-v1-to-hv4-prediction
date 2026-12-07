"""Stage 4 (revision): statistics, noise-ceiling normalization and the headroom control.

Run after 03_hierarchy_and_scaling.py (needs its saved test predictions). numpy only.
1. Per subject and target: bootstrap over TEST IMAGES (B=1000) of the kernel-ridge gain
   (mean r_krr - mean r_ridge), giving a 95% CI and two-sided p.
2. Group level (8 subjects): exact sign-flip permutation test on the mean gain (2^8 patterns)
   and a sign test.
3. Noise ceiling: NSD ncsnr mapped from fsaverage to the challenge-space vertices.
   ceiling r = sqrt(ncsnr^2 / (ncsnr^2 + 1/N_REPS)). N_REPS = 3 assumes each image's response is
   the mean of 3 trials (the NSD design); images with fewer repeats make this ceiling slightly
   optimistic, so normalized scores are slightly conservative.
4. Headroom control (primary, ceiling-free): share of ridge's residual variance that kernel
   ridge recovers:  sum(r_krr^2 - r_ridge^2) / sum(1 - r_ridge^2).
   If the V2 < V3 < hV4 gain trend survives this normalization, it is not just because hV4
   has more room to improve. A ceiling-based version is also reported, but see the caveat:
   in V1 -> hV4 prediction, many vertices beat the stimulus noise ceiling, because V1 and hV4
   share trial-to-trial noise that a brain-to-brain model can exploit. So the NSD ceiling is
   not a true upper bound here and is reported only descriptively.
5. Hierarchy and scaling trends: per-subject slope (gain vs area position; gain vs log2 of the
   training fraction), then the exact sign-flip test on the 8 slopes.
Outputs: outputs_nsd/revision_stats.json and outputs_nsd/revision_stats.md
Usage: python scripts/nsd/04_stats.py
"""
import itertools, json, os, struct, sys
import numpy as np
from common import DATA, OUT, SUBJECTS, colwise_r, get_split, save_json

TARGETS = ["V2", "V3", "hV4"]
B = 1000
N_REPS = 3
SEED = 0


def read_mgh(path):
    b = open(path, "rb").read()
    _, w, h, d, nf, typ = struct.unpack(">6i", b[:24])
    assert typ == 3, "expected float32 MGH"
    return np.frombuffer(b[284:284 + 4 * w * h * d * nf], dtype=">f4").astype(np.float64)


def ceiling_r(s, area, z):
    """Noise-ceiling r for each challenge-space vertex of `area`."""
    out = np.empty(z[f"{area}_index"].size)
    for hi, h in enumerate(("lh", "rh")):
        allmask = np.load(os.path.join(DATA, f"subj{s:02d}", "roi_masks", f"{h}.all-vertices_fsaverage_space.npy"))
        fs_of_challenge = np.where(allmask)[0]
        # sanity check: the challenge-space ROI mask must equal the fsaverage mask at these vertices
        rc = np.load(os.path.join(DATA, f"subj{s:02d}", "roi_masks", f"{h}.prf-visualrois_challenge_space.npy"))
        rf = np.load(os.path.join(DATA, f"subj{s:02d}", "roi_masks", f"{h}.prf-visualrois_fsaverage_space.npy"))
        assert np.array_equal(rf[fs_of_challenge], rc), f"vertex mapping mismatch subj{s:02d} {h}"
        nc = read_mgh(os.path.join(DATA, "ncsnr", f"subj{s:02d}_{h}.ncsnr.mgh"))
        m = z[f"{area}_hemi"] == hi
        snr = nc[fs_of_challenge[z[f"{area}_index"][m]]]
        out[m] = np.sqrt(snr ** 2 / (snr ** 2 + 1.0 / N_REPS))
    return out


def sq(r):
    return r * np.abs(r)          # signed r^2


def bootstrap_gain(Y, Pr, Pk, rng):
    n = len(Y)
    g = np.empty(B)
    for b in range(B):
        i = rng.integers(0, n, n)
        g[b] = (colwise_r(Y[i], Pk[i]) - colwise_r(Y[i], Pr[i])).mean()
    return g


def signflip_p(x):
    x = np.asarray(x, float)
    obs = abs(x.mean())
    flips = np.array(list(itertools.product([1, -1], repeat=len(x))))
    return float((np.abs((flips * x).mean(1)) >= obs - 1e-15).mean())


def sign_test_p(x):
    x = np.asarray(x); n = int((x != 0).sum()); k = int((x > 0).sum())
    from math import comb
    tail = sum(comb(n, j) for j in range(0, min(k, n - k) + 1)) / 2 ** n
    return float(min(1.0, 2 * tail))


def analyze_subject(s, rng):
    z = np.load(os.path.join(DATA, f"subj{s:02d}", "early_visual.npz"))
    n = z["V1"].shape[0]
    _, te = get_split(s, n)
    d3 = os.path.join(OUT, f"subj{s:02d}", "stage3a")
    meta = json.load(open(os.path.join(d3, "results.json")))
    res = {"hierarchy": {}, "edges": []}
    for t in TARGETS:
        if meta["hierarchy"][t].get("krr_at_edge"):
            res["edges"].append(f"hierarchy {t}")
        Y = np.asarray(z[t][te], dtype=np.float64)
        Pr = np.load(os.path.join(d3, f"pred_ridge_V1to{t}.npy")).astype(np.float64)
        Pk = np.load(os.path.join(d3, f"pred_krr_V1to{t}.npy")).astype(np.float64)
        rr, rk = colwise_r(Y, Pr), colwise_r(Y, Pk)
        g = bootstrap_gain(Y, Pr, Pk, rng)
        c = ceiling_r(s, t, z)
        ok = c > 0
        head = np.maximum(c[ok] ** 2 - sq(rr[ok]), 0).sum()
        resid = (1 - sq(rr)).sum()
        res["hierarchy"][t] = {
            "r_ridge": float(rr.mean()), "r_krr": float(rk.mean()), "gain": float((rk - rr).mean()),
            "gain_ci95": [float(np.percentile(g, 2.5)), float(np.percentile(g, 97.5))],
            "gain_p_boot": float(min(1.0, 2 * min((g <= 0).mean(), (g >= 0).mean()))),
            "mean_ceiling_r": float(c[ok].mean()),
            "frac_explainable_ridge": float(sq(rr[ok]).sum() / (c[ok] ** 2).sum()),
            "frac_explainable_krr": float(sq(rk[ok]).sum() / (c[ok] ** 2).sum()),
            "headroom_share": float((sq(rk) - sq(rr)).sum() / resid),
            "headroom_share_vs_ceiling": float((sq(rk[ok]) - sq(rr[ok])).sum() / head) if head > 0 else float("nan"),
            "frac_vertices_ridge_above_ceiling": float((rr[ok] > c[ok]).mean()),
            "n_vertices": int(rr.size), "n_vertices_with_ceiling": int(ok.sum()),
        }
    sc = meta.get("scaling", {})
    res["scaling"] = {}
    for frac, runs in sc.items():
        res["scaling"][frac] = float(np.mean([r["krr"] - r["ridge"] for r in runs]))
        res["edges"] += [f"scaling {frac} rep{i}" for i, r in enumerate(runs) if r.get("krr_at_edge")]
    return res


def main():
    rng = np.random.default_rng(SEED)
    per = {}
    for s in SUBJECTS:
        per[s] = analyze_subject(s, rng)
        h = per[s]["hierarchy"]
        print(f"subj{s:02d} " + "  ".join(
            f"{t}: gain={h[t]['gain']:+.4f} [{h[t]['gain_ci95'][0]:+.4f},{h[t]['gain_ci95'][1]:+.4f}] "
            f"headroom={h[t]['headroom_share']:.3f}" for t in TARGETS), flush=True)

    group = {"hierarchy": {}, "trends": {}}
    for t in TARGETS:
        gains = [per[s]["hierarchy"][t]["gain"] for s in SUBJECTS]
        heads = [per[s]["hierarchy"][t]["headroom_share"] for s in SUBJECTS]
        group["hierarchy"][t] = {
            "mean_gain": float(np.mean(gains)), "subjects_positive": int(np.sum(np.array(gains) > 0)),
            "subjects_boot_ci_above_0": int(sum(per[s]["hierarchy"][t]["gain_ci95"][0] > 0 for s in SUBJECTS)),
            "signflip_p": signflip_p(gains), "sign_test_p": sign_test_p(gains),
            "mean_headroom_share": float(np.nanmean(heads)),
            "mean_frac_explainable_ridge": float(np.mean([per[s]["hierarchy"][t]["frac_explainable_ridge"] for s in SUBJECTS])),
            "mean_frac_explainable_krr": float(np.mean([per[s]["hierarchy"][t]["frac_explainable_krr"] for s in SUBJECTS])),
            "mean_ceiling_r": float(np.mean([per[s]["hierarchy"][t]["mean_ceiling_r"] for s in SUBJECTS])),
            "mean_frac_vertices_ridge_above_ceiling": float(np.mean([per[s]["hierarchy"][t]["frac_vertices_ridge_above_ceiling"] for s in SUBJECTS])),
        }
    pos = np.arange(len(TARGETS))
    for key in ("gain", "headroom_share"):
        slopes, mono = [], 0
        for s in SUBJECTS:
            v = np.array([per[s]["hierarchy"][t][key] for t in TARGETS])
            slopes.append(float(np.polyfit(pos, v, 1)[0]))
            mono += int(np.all(np.diff(v) > 0))
        group["trends"][f"hierarchy_{key}"] = {"slopes": slopes, "mean_slope": float(np.mean(slopes)),
                                               "subjects_monotonic": mono, "signflip_p": signflip_p(slopes)}
    fr = sorted(per[SUBJECTS[0]]["scaling"], key=float)
    if fr:
        slopes = [float(np.polyfit(np.log2([float(f) for f in fr]), [per[s]["scaling"][f] for f in fr], 1)[0])
                  for s in SUBJECTS]
        group["trends"]["scaling_gain"] = {"fractions": fr, "slopes_per_log2": slopes,
                                           "mean_gain_by_fraction": {f: float(np.mean([per[s]["scaling"][f] for s in SUBJECTS])) for f in fr},
                                           "mean_slope": float(np.mean(slopes)), "signflip_p": signflip_p(slopes)}
    group["edges"] = {f"subj{s:02d}": per[s]["edges"] for s in SUBJECTS if per[s]["edges"]}

    save_json({"settings": {"bootstrap": B, "n_reps_for_ceiling": N_REPS, "seed": SEED},
               "per_subject": {f"subj{s:02d}": per[s] for s in SUBJECTS}, "group": group},
              os.path.join(OUT, "revision_stats.json"))

    L = ["# Revision statistics (V1 -> V2/V3/hV4, kernel ridge vs ridge)", "",
         f"Bootstrap over test images (B={B}); exact sign-flip test across {len(SUBJECTS)} subjects; "
         f"noise ceiling from NSD ncsnr assuming {N_REPS} repeats per image.", "",
         "| Target | Mean gain (r) | Subjects > 0 | Subjects with CI > 0 | Sign-flip p | Headroom share (residual) | Ceiling r | Ridge % of ceiling | Vertices with ridge r > ceiling |",
         "|---|---|---|---|---|---|---|---|---|"]
    for t in TARGETS:
        g = group["hierarchy"][t]
        L.append(f"| V1→{t} | {g['mean_gain']:+.4f} | {g['subjects_positive']}/8 | {g['subjects_boot_ci_above_0']}/8 | "
                 f"{g['signflip_p']:.4f} | {100*g['mean_headroom_share']:.2f}% | {g['mean_ceiling_r']:.3f} | "
                 f"{100*g['mean_frac_explainable_ridge']:.1f}% | {100*g['mean_frac_vertices_ridge_above_ceiling']:.0f}% |")
    L += ["", "## Trends", ""]
    for k, v in group["trends"].items():
        extra = f", monotonic in {v['subjects_monotonic']}/8 subjects" if "subjects_monotonic" in v else ""
        L.append(f"- **{k}**: mean slope {v['mean_slope']:+.5f}, sign-flip p = {v['signflip_p']:.4f}{extra}")
    if "scaling_gain" in group["trends"]:
        L.append("- mean gain by training fraction: " + ", ".join(
            f"{float(f):.0%}: {x:+.4f}" for f, x in group["trends"]["scaling_gain"]["mean_gain_by_fraction"].items()))
    L += ["", "## Grid-edge hits", ""]
    L += [f"- {k}: {', '.join(v)}" for k, v in group["edges"].items()] or ["- none"]
    open(os.path.join(OUT, "revision_stats.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
