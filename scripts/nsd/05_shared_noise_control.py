"""Stage 5 (revision): shared-noise control via global signal regression (GSR).

Problem: V1 and its targets share trial-to-trial fluctuations (arousal, head motion, global
BOLD drift) that are not driven by the image. A brain-to-brain model can exploit them, which is
why ridge beats the NSD stimulus noise ceiling on most vertices. Question: is the kernel-ridge
gain over ridge, and its increase from V2 to hV4, still present once the shared global signal
is removed?
Method (fit on training images only): z-score every vertex of V1, V2, V3, hV4; the global signal
g is the mean over all of those vertices for each image; regress g out of every vertex (one
slope per vertex, estimated on training images); then rerun the same ridge vs RBF kernel ridge
comparison as stage 3a (same split, same grids, same CV) and bootstrap the gain over test images.
Caveat: g also contains some genuinely image-driven signal (e.g. overall contrast), so GSR is
conservative: it can remove real signal as well as shared noise.
Outputs: outputs_nsd/subjXX/stage5_gsr/, outputs_nsd/shared_noise_control.{json,md}
Usage: python scripts/nsd/05_shared_noise_control.py [subjects...]
"""
import importlib.util, json, os, sys, time
import numpy as np
from common import AREAS, OUT, SUBJECTS, colwise_r, get_split, load_subject, save_json, subj_dir

HERE = os.path.dirname(os.path.abspath(__file__))
def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fname))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
H = _load("hier", "03_hierarchy_and_scaling.py")     # fit_eval, grids
ST = _load("stats", "04_stats.py")                    # bootstrap_gain, signflip_p
TARGETS = H.TARGETS


def global_signal_regress(d, tr):
    """Return GSR-cleaned copies of every area; all estimates use training images only."""
    z = {}
    for a in AREAS:
        mu, sd = d[a][tr].mean(0), d[a][tr].std(0)
        z[a] = (d[a] - mu) / np.where(sd > 0, sd, 1.0)
    g = np.concatenate([z[a] for a in AREAS], axis=1).mean(1)
    gc = g - g[tr].mean()
    beta_den = (gc[tr] ** 2).sum()
    out = {}
    for a in AREAS:
        beta = (gc[tr][:, None] * z[a][tr]).sum(0) / beta_den
        out[a] = z[a] - gc[:, None] * beta[None, :]
    # mean fraction of each vertex's (unit) training variance explained by the global signal
    var_gc = float((gc[tr] ** 2).mean())
    var_g = float(np.mean(np.concatenate([((gc[tr][:, None] * z[a][tr]).sum(0) / beta_den) ** 2 * var_gc
                                          for a in AREAS])))
    return out, var_g


def run_subject(s, rng):
    t0 = time.time()
    d = load_subject(s)
    tr, te = get_split(s, len(d["V1"]))
    clean, var_g = global_signal_regress(d, tr)
    res_h = H.fit_eval(clean["V1"], {t: clean[t] for t in TARGETS}, tr, te)
    out = os.path.join(subj_dir(s), "stage5_gsr"); os.makedirs(out, exist_ok=True)
    raw = json.load(open(os.path.join(subj_dir(s), "stage3a", "results.json")))["hierarchy"]
    res = {"subject": s, "mean_variance_removed_by_gsr": var_g, "targets": {}}
    print(f"  subj{s:02d} global signal explains {100*var_g:.1f}% of vertex variance on average", flush=True)
    for t, v in res_h.items():
        Y = clean[t][te]
        g = ST.bootstrap_gain(Y, v["pred_ridge"], v["pred_krr"], rng)
        np.save(os.path.join(out, f"r_ridge_V1to{t}.npy"), v["r_ridge"].astype(np.float32))
        np.save(os.path.join(out, f"r_krr_V1to{t}.npy"), v["r_krr"].astype(np.float32))
        rr, rk = v["r_ridge"], v["r_krr"]
        res["targets"][t] = {
            "r_ridge": float(rr.mean()), "r_krr": float(rk.mean()), "gain": float((rk - rr).mean()),
            "gain_ci95": [float(np.percentile(g, 2.5)), float(np.percentile(g, 97.5))],
            "headroom_share": float((ST.sq(rk) - ST.sq(rr)).sum() / (1 - ST.sq(rr)).sum()),
            "raw_r_ridge": raw[t]["r_ridge"], "raw_gain": raw[t]["krr_minus_ridge"],
            "krr_gamma_mult": v["krr_gamma_mult"], "krr_alpha": v["krr_alpha"], "ridge_alpha": v["ridge_alpha"],
            "krr_at_edge": v["krr_at_edge"], "ridge_alpha_at_edge": bool(v["ridge_alpha_at_edge"]),
        }
        x = res["targets"][t]
        print(f"  subj{s:02d} V1->{t} GSR: ridge={x['r_ridge']:.4f} (raw {x['raw_r_ridge']:.4f}) "
              f"gain={x['gain']:+.4f} [{x['gain_ci95'][0]:+.4f},{x['gain_ci95'][1]:+.4f}] "
              f"(raw {x['raw_gain']:+.4f}) edge={x['krr_at_edge']}", flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    save_json(res, os.path.join(out, "results.json"))
    print(f"subj{s:02d} stage5 done ({res['seconds']}s)", flush=True)
    return res


def summarize(per):
    subs = sorted(per)
    grp = {"targets": {}, "trends": {}}
    for t in TARGETS:
        gains = [per[s]["targets"][t]["gain"] for s in subs]
        grp["targets"][t] = {
            "mean_gain_gsr": float(np.mean(gains)),
            "mean_gain_raw": float(np.mean([per[s]["targets"][t]["raw_gain"] for s in subs])),
            "mean_r_ridge_gsr": float(np.mean([per[s]["targets"][t]["r_ridge"] for s in subs])),
            "mean_r_ridge_raw": float(np.mean([per[s]["targets"][t]["raw_r_ridge"] for s in subs])),
            "subjects_positive": int(np.sum(np.array(gains) > 0)),
            "subjects_ci_above_0": int(sum(per[s]["targets"][t]["gain_ci95"][0] > 0 for s in subs)),
            "signflip_p": ST.signflip_p(gains),
            "mean_headroom_share": float(np.mean([per[s]["targets"][t]["headroom_share"] for s in subs])),
        }
    pos = np.arange(len(TARGETS))
    for key in ("gain", "headroom_share"):
        slopes = [float(np.polyfit(pos, [per[s]["targets"][t][key] for t in TARGETS], 1)[0]) for s in subs]
        mono = sum(int(np.all(np.diff([per[s]["targets"][t][key] for t in TARGETS]) > 0)) for s in subs)
        grp["trends"][f"hierarchy_{key}"] = {"mean_slope": float(np.mean(slopes)), "signflip_p": ST.signflip_p(slopes),
                                             "subjects_monotonic": mono}
    grp["edges"] = [f"subj{s:02d} {t}" for s in subs for t in TARGETS if per[s]["targets"][t]["krr_at_edge"]]
    save_json({"per_subject": {f"subj{s:02d}": per[s] for s in subs}, "group": grp},
              os.path.join(OUT, "shared_noise_control.json"))
    n = len(subs)
    L = ["# Shared-noise control: global signal regression (GSR)", "",
         f"{n} subjects. Ridge vs RBF kernel ridge after removing the global signal from V1 and each target.", "",
         "| Target | Ridge r raw → GSR | Gain raw | Gain GSR | Subjects > 0 | Subjects with CI > 0 | Sign-flip p | Headroom share (GSR) |",
         "|---|---|---|---|---|---|---|---|"]
    for t in TARGETS:
        g = grp["targets"][t]
        L.append(f"| V1→{t} | {g['mean_r_ridge_raw']:.3f} → {g['mean_r_ridge_gsr']:.3f} | {g['mean_gain_raw']:+.4f} | "
                 f"{g['mean_gain_gsr']:+.4f} | {g['subjects_positive']}/{n} | {g['subjects_ci_above_0']}/{n} | "
                 f"{g['signflip_p']:.4f} | {100*g['mean_headroom_share']:.2f}% |")
    L += ["", "## Hierarchy trends after GSR", ""]
    for k, v in grp["trends"].items():
        L.append(f"- **{k}**: mean slope {v['mean_slope']:+.5f}, sign-flip p = {v['signflip_p']:.4f}, "
                 f"monotonic in {v['subjects_monotonic']}/{n} subjects")
    L += ["", "## Grid-edge hits", ""] + ([f"- {e}" for e in grp["edges"]] or ["- none"])
    open(os.path.join(OUT, "shared_noise_control.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    subs = [int(a) for a in sys.argv[1:] if a.isdigit()] or SUBJECTS
    rng = np.random.default_rng(0)
    per = {s: run_subject(s, rng) for s in subs}
    summarize(per)
