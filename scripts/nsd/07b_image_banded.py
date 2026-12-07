"""Stage 7b (audit fix): image + V1 prediction with SEPARATE penalties for each input (banded ridge).

In stage 7, "image + V1" was one ridge with a single penalty on the concatenated inputs, which
penalizes the 1,000 image components and the V1 vertices equally; for V2/V3 it scored slightly below
V1 alone, a sign the shared penalty was a poor fit. Here each block gets its own penalty: the image
block is rescaled by sqrt(w) before a standard ridge, so (w, alpha) together set two independent
penalties. (w, alpha) are chosen by 5-fold CV inside the training images; test images are used once.
Reported per target: image only, V1 only (both fine-grid ridge) and image + V1 (banded), test r.
Outputs: outputs_nsd/image_banded.{json,md}
Usage: python scripts/nsd/07b_image_banded.py
"""
import importlib.util, json, os
import numpy as np
from common import DATA, OUT, SUBJECTS, Standardizer, colwise_r, get_split, kfold, load_subject, save_json, subj_dir

HERE = os.path.dirname(os.path.abspath(__file__))
def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fname))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
IC = _load("img", "07_image_control.py")
FR = _load("fine", "08_fine_ridge_check.py")
ST = _load("stats", "04_stats.py")
TARGETS = ["V2", "V3", "hV4"]
WEIGHTS = np.logspace(-2, 2, 9)          # relative weight of the image block
ALPHAS = np.logspace(-1, 6, 57)          # 0.125-decade steps


def safe_svd(A):
    """numpy's default SVD (gesdd) occasionally fails to converge on large matrices; fall back to
    the slower but more robust gesvd driver."""
    try:
        return np.linalg.svd(A, full_matrices=False)
    except np.linalg.LinAlgError:
        import scipy.linalg
        print("    (SVD fallback to gesvd)", flush=True)
        return scipy.linalg.svd(A, full_matrices=False, lapack_driver="gesvd")


def banded(F, V, Ys, tr, te):
    sc = {t: np.zeros((len(WEIGHTS), len(ALPHAS))) for t in Ys}
    for fi, vi in kfold(len(tr)):
        sf, sv = Standardizer().fit(F[tr][fi]), Standardizer().fit(V[tr][fi])
        for wi, w in enumerate(WEIGHTS):
            Xf = np.hstack([np.sqrt(w) * sf(F[tr][fi]), sv(V[tr][fi])])
            Xv = np.hstack([np.sqrt(w) * sf(F[tr][vi]), sv(V[tr][vi])])
            xm = Xf.mean(0)
            U, s, Vt = safe_svd(Xf - xm)
            XvV = (Xv - xm) @ Vt.T
            for t, Y in Ys.items():
                sy = Standardizer().fit(Y[tr][fi]); Yf, Yv = sy(Y[tr][fi]), sy(Y[tr][vi])
                ym = Yf.mean(0, keepdims=True); UtY = U.T @ (Yf - ym)
                for ai, al in enumerate(ALPHAS):
                    sc[t][wi, ai] += colwise_r(Yv, XvV @ ((s / (s ** 2 + al))[:, None] * UtY) + ym).mean()
    out = {}
    sf, sv = Standardizer().fit(F[tr]), Standardizer().fit(V[tr])
    for t, Y in Ys.items():
        wi, ai = np.unravel_index(int(sc[t].argmax()), sc[t].shape)
        w, al = WEIGHTS[wi], ALPHAS[ai]
        Xf = np.hstack([np.sqrt(w) * sf(F[tr]), sv(V[tr])]); Xt = np.hstack([np.sqrt(w) * sf(F[te]), sv(V[te])])
        xm = Xf.mean(0); U, s, Vt = safe_svd(Xf - xm)
        sy = Standardizer().fit(Y[tr]); Yf = sy(Y[tr]); ym = Yf.mean(0, keepdims=True)
        P = (Xt - xm) @ Vt.T @ ((s / (s ** 2 + al))[:, None] * (U.T @ (Yf - ym))) + ym
        out[t] = {"r": float(colwise_r(sy(Y[te]), P).mean()), "image_weight": float(w), "alpha": float(al),
                  "at_edge": bool(wi in (0, len(WEIGHTS) - 1) or ai in (0, len(ALPHAS) - 1))}
    return out


def main():
    per = {}
    for s in SUBJECTS:
        ck = os.path.join(subj_dir(s), "stage7b_banded.json")
        if os.path.exists(ck):
            per[s] = {t: v for t, v in json.load(open(ck)).items()}
            print(f"subj{s:02d} already done, loaded", flush=True)
            continue
        d = load_subject(s)
        tr, te = get_split(s, len(d["V1"]))
        feats = np.load(os.path.join(DATA, f"subj{s:02d}", "image_features.npz"))
        raw = np.hstack([feats["conv5_pool3"], feats["fc6"]]).astype(np.float64)
        mu, W = IC.pca_fit(raw[tr], IC.N_PC)
        F = (raw - mu) @ W
        Ys = {t: d[t] for t in TARGETS}
        img = FR.ridge_fine(F, Ys, tr, te)
        v1 = FR.ridge_fine(d["V1"], Ys, tr, te)
        bd = banded(F, d["V1"], Ys, tr, te)
        per[s] = {t: {"image_only": float(img[t][0].mean()), "v1_only": float(v1[t][0].mean()),
                      "image_plus_v1": bd[t]["r"], "image_weight": bd[t]["image_weight"],
                      "alpha": bd[t]["alpha"], "at_edge": bd[t]["at_edge"]} for t in TARGETS}
        save_json(per[s], ck)
        print(f"subj{s:02d} " + "  ".join(f"{t}: img={per[s][t]['image_only']:.3f} V1={per[s][t]['v1_only']:.3f} "
                                          f"both={per[s][t]['image_plus_v1']:.3f}{' EDGE' if per[s][t]['at_edge'] else ''}"
                                          for t in TARGETS), flush=True)
    L = ["# Image + V1 with separate penalties (banded ridge)", "",
         "| Target | Image only | V1 only | Image + V1 (banded) | Unique gain from image | Subjects where both > V1 | Sign-flip p |",
         "|---|---|---|---|---|---|---|"]
    summ = {}
    for t in TARGETS:
        diff = np.array([per[s][t]["image_plus_v1"] - per[s][t]["v1_only"] for s in SUBJECTS])
        m = {k: float(np.mean([per[s][t][k] for s in SUBJECTS])) for k in ("image_only", "v1_only", "image_plus_v1")}
        summ[t] = {**m, "unique_image_gain": float(diff.mean()), "positive": int((diff > 0).sum()), "signflip_p": ST.signflip_p(diff)}
        L.append(f"| V1→{t} | {m['image_only']:.3f} | {m['v1_only']:.3f} | {m['image_plus_v1']:.3f} | {diff.mean():+.4f} | "
                 f"{(diff > 0).sum()}/8 | {summ[t]['signflip_p']:.4f} |")
    edges = [f"subj{s:02d} {t}" for s in SUBJECTS for t in TARGETS if per[s][t]["at_edge"]]
    L += ["", "Grid-edge hits: " + (", ".join(edges) if edges else "none")]
    save_json({"per_subject": per, "summary": summ, "weights": WEIGHTS, "alphas": ALPHAS}, os.path.join(OUT, "image_banded.json"))
    open(os.path.join(OUT, "image_banded.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
