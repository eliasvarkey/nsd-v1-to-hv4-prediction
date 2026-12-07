"""Stage 7: stimulus (image-feature) control.

Question: is the kernel-ridge gain over ridge (V1 -> V2/V3/hV4) still present after removing
everything that a linear model of the *image* can explain?

Step A (features): find each subject's Algonauts training images under data/ (folders or zips whose
  name contains 'training_images' and a subject tag like '-s3' or 'subj03'), run them through an
  ImageNet-pretrained AlexNet, keep conv5 (pooled to 3x3) and fc6 activations, and save them to
  data/nsd/subjXX/image_features.npz in the same order as the fMRI rows (train-0001, train-0002 ...).
  With --delete-images the images are deleted once a subject's features are saved and verified.
Step B (control, fit on training images only): reduce the features with PCA (fit on training
  images), predict every vertex of V1, V2, V3 and hV4 from the features with ridge (alpha by
  5-fold CV), and replace each area by its residual (out-of-fold predictions for training images,
  full-training-set model for test images). Then rerun the stage-3a ridge vs RBF kernel ridge
  comparison on the residuals, with the same split, grids and CV, and bootstrap the gain.
  Also reported: how well the image alone, V1 alone, and image + V1 predict each target (ridge).
Resumable: subjects whose outputs already exist are skipped. A failure in one subject is logged and
the run continues with the next.
Usage: python scripts/nsd/07_image_control.py [subjects...] [--delete-images]
"""
import glob, importlib.util, json, os, re, shutil, sys, time, traceback, zipfile
import numpy as np
from common import (ALPHAS, AREAS, DATA, OUT, ROOT, SUBJECTS, Standardizer, RidgeSVD, colwise_r,
                    get_split, kfold, load_subject, save_json, subj_dir)

HERE = os.path.dirname(os.path.abspath(__file__))
def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fname))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
H = _load("hier", "03_hierarchy_and_scaling.py")
TARGETS = H.TARGETS
EXPECTED = {1: 9841, 2: 9841, 3: 9082, 4: 8779, 5: 9841, 6: 9082, 7: 9841, 8: 8779}
N_PC = 1000


# ---------------------------------------------------------------- step A: images -> features
def find_image_source(s):
    """Folders holding train-*.png, or zips, for subject s. Accepts the tutorial-folder download
    (training_images folder/zip) and the challenge-folder download (subjXX.zip, all files)."""
    pats = [rf"(?:-|_)s0?{s}(?!\d)", rf"subj0?{s}(?!\d)"]
    dirs, zips = [], []
    for p in glob.glob(os.path.join(ROOT, "data", "**", "*"), recursive=True):
        low = p.lower()
        if "_images_tmp" in low or not any(re.search(pt, low) for pt in pats):
            continue
        if low.endswith(".zip"):
            zips.append(p)
        elif os.path.isdir(p) and "training_images" in os.path.basename(low) and \
                glob.glob(os.path.join(p, "**", "train-*.png"), recursive=True):
            dirs.append(p)
    return (sorted(dirs, key=len)[0] if dirs else None), sorted(set(zips))


def unzip_all(zips, dest):
    """Extract only training-image PNGs (works for training_images zips and full subjXX.zip)."""
    os.makedirs(dest, exist_ok=True)
    n = 0
    for z in zips:
        with zipfile.ZipFile(z) as zf:
            for m in zf.namelist():
                ml = m.lower()
                if ml.endswith(".png") and "train-" in os.path.basename(ml) and "test" not in ml:
                    zf.extract(m, dest); n += 1
    print(f"    extracted {n} training images from {len(zips)} zip(s)", flush=True)
    return dest


def list_pngs(folder):
    files = glob.glob(os.path.join(folder, "**", "train-*.png"), recursive=True)
    files = sorted(set(files), key=lambda f: int(re.search(r"train-(\d+)", os.path.basename(f)).group(1)))
    return files


def extract_features(files):
    import torch, torchvision
    from PIL import Image
    torch.set_num_threads(max(1, os.cpu_count() - 1))
    w = torchvision.models.AlexNet_Weights.IMAGENET1K_V1
    net = torchvision.models.alexnet(weights=w).eval()
    tf = w.transforms()
    conv, fc6 = [], []
    pool = torch.nn.AdaptiveAvgPool2d(3)
    with torch.no_grad():
        for i in range(0, len(files), 64):
            x = torch.stack([tf(Image.open(f).convert("RGB")) for f in files[i:i + 64]])
            c5 = net.features(x)                                   # (b, 256, 6, 6)
            conv.append(pool(c5).flatten(1).numpy())                # 256*9 = 2304
            h = net.avgpool(c5).flatten(1)
            fc6.append(net.classifier[2](net.classifier[1](h)).numpy())   # Linear + ReLU -> 4096
            if (i // 64) % 20 == 0:
                print(f"    features {min(i + 64, len(files))}/{len(files)}", flush=True)
    return np.concatenate(conv).astype(np.float32), np.concatenate(fc6).astype(np.float32)


def ensure_features(s, delete_images):
    out = os.path.join(DATA, f"subj{s:02d}", "image_features.npz")
    if os.path.exists(out):
        return out
    folder, zips = find_image_source(s)
    tmp = None
    if folder is None and zips:
        tmp = unzip_all(zips, os.path.join(DATA, f"subj{s:02d}", "_images_tmp"))
        folder = tmp
    if folder is None:
        raise FileNotFoundError(f"no training_images folder or zip found for subject {s} under data/")
    files = list_pngs(folder)
    idx = [int(re.search(r"train-(\d+)", os.path.basename(f)).group(1)) for f in files]
    if len(files) != EXPECTED[s] or idx != list(range(1, EXPECTED[s] + 1)):
        raise ValueError(f"subject {s}: found {len(files)} images in {folder}, expected {EXPECTED[s]} "
                         f"numbered train-0001..; check that the right subject's images were downloaded")
    print(f"  subj{s:02d} extracting features from {len(files)} images in {folder}", flush=True)
    conv, fc6 = extract_features(files)
    nsd_ids = np.array([int(re.search(r"nsd-(\d+)", os.path.basename(f)).group(1)) for f in files])
    np.savez(out, conv5_pool3=conv, fc6=fc6, nsd_id=nsd_ids)
    chk = np.load(out)
    assert chk["conv5_pool3"].shape[0] == EXPECTED[s] and np.isfinite(chk["fc6"]).all()
    if delete_images:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)
            for z in zips:
                os.remove(z)
        else:
            shutil.rmtree(folder, ignore_errors=True)
            for z in zips:
                os.remove(z)
        print(f"  subj{s:02d} images deleted after saving features", flush=True)
    return out


# ---------------------------------------------------------------- step B: control analysis
def pca_fit(F, k):
    mu = F.mean(0, keepdims=True)
    U, sv, Vt = np.linalg.svd(F - mu, full_matrices=False)
    return mu, Vt[:k].T


def ridge_cv_alpha(X, Y, idx):
    sc = np.zeros(len(ALPHAS))
    for fi, vi in kfold(len(idx)):
        sx, sy = Standardizer().fit(X[idx][fi]), Standardizer().fit(Y[idx][fi])
        m = RidgeSVD().fit(sx(X[idx][fi]), sy(Y[idx][fi]))
        for a, al in enumerate(ALPHAS):
            sc[a] += colwise_r(sy(Y[idx][vi]), m.predict(sx(X[idx][vi]), al)).mean()
    return float(ALPHAS[int(sc.argmax())])


def ridge_fit_predict(X, Y, fit_idx, pred_idx, alpha):
    sx, sy = Standardizer().fit(X[fit_idx]), Standardizer().fit(Y[fit_idx])
    m = RidgeSVD().fit(sx(X[fit_idx]), sy(Y[fit_idx]))
    return m.predict(sx(X[pred_idx]), alpha) * sy.sd + sy.mu


def residualize(F, Y, tr, te):
    """Remove the image-predictable part of Y. Out-of-fold for training rows."""
    a = ridge_cv_alpha(F, Y, tr)
    R = np.empty_like(Y)
    for fi, vi in kfold(len(tr), seed=7):
        R[tr[vi]] = Y[tr[vi]] - ridge_fit_predict(F, Y, tr[fi], tr[vi], a)
    R[te] = Y[te] - ridge_fit_predict(F, Y, tr, te, a)
    return R, a


def test_r(X, Y, tr, te):
    a = ridge_cv_alpha(X, Y, tr)
    P = ridge_fit_predict(X, Y, tr, te, a)
    sy = Standardizer().fit(Y[tr])
    return float(colwise_r(sy(Y[te]), sy(P)).mean())


def run_subject(s, rng):
    out = os.path.join(subj_dir(s), "stage7_image"); os.makedirs(out, exist_ok=True)
    rj = os.path.join(out, "results.json")
    if os.path.exists(rj):
        print(f"  subj{s:02d} already done, skipping", flush=True)
        return json.load(open(rj))
    t0 = time.time()
    feats = np.load(ensure_features(s, "--delete-images" in sys.argv))
    d = load_subject(s)
    tr, te = get_split(s, len(d["V1"]))
    raw = np.hstack([feats["conv5_pool3"], feats["fc6"]]).astype(np.float64)
    assert raw.shape[0] == len(d["V1"])
    mu, W = pca_fit(raw[tr], N_PC)                       # PCA on training images only
    F = (raw - mu) @ W
    res = {"subject": s, "n_pc": N_PC, "feature_layers": ["alexnet conv5 (3x3 pooled)", "alexnet fc6"],
           "targets": {}, "prediction_r": {}}
    # how much each source explains (ridge, test images)
    for t in TARGETS:
        res["prediction_r"][t] = {"image_only": test_r(F, d[t], tr, te),
                                  "v1_only": test_r(d["V1"], d[t], tr, te),
                                  "image_plus_v1": test_r(np.hstack([F, d["V1"]]), d[t], tr, te)}
    # residualize every area on the image, then ridge vs kernel on the residuals
    clean, img_alpha = {}, {}
    for a in AREAS:
        clean[a], img_alpha[a] = residualize(F, d[a], tr, te)
    res["image_ridge_alpha"] = img_alpha
    h = H.fit_eval(clean["V1"], {t: clean[t] for t in TARGETS}, tr, te)
    for t, v in h.items():
        gain_v = v["r_krr"] - v["r_ridge"]
        np.save(os.path.join(out, f"gain_V1to{t}.npy"), gain_v.astype(np.float32))
        res["targets"][t] = {"r_ridge": float(v["r_ridge"].mean()), "r_krr": float(v["r_krr"].mean()),
                             "gain": float(gain_v.mean()), "krr_gamma_mult": v["krr_gamma_mult"],
                             "krr_alpha": v["krr_alpha"], "krr_at_edge": v["krr_at_edge"]}
        p = res["prediction_r"][t]
        print(f"  subj{s:02d} V1->{t}: image={p['image_only']:.3f} V1={p['v1_only']:.3f} "
              f"image+V1={p['image_plus_v1']:.3f} | after removing image: ridge={v['r_ridge'].mean():.4f} "
              f"krr={v['r_krr'].mean():.4f} gain={gain_v.mean():+.4f} edge={v['krr_at_edge']}", flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    save_json(res, rj)
    return res


def summarize(per):
    subs = sorted(per)
    L = ["# Stimulus (image-feature) control", "",
         f"{len(subs)} subjects. AlexNet conv5+fc6 features (PCA {N_PC}, fit on training images). "
         "Each area residualized on the image features (ridge, out-of-fold on training images); "
         "then ridge vs RBF kernel ridge on the residuals.", "",
         "| Target | Image-only r | V1-only r | Image+V1 r | Gain after image removed | Subjects > 0 | Sign-flip p |",
         "|---|---|---|---|---|---|---|"]
    summ = {}
    for t in TARGETS:
        g = np.array([per[s]["targets"][t]["gain"] for s in subs])
        flips = np.array([[1 if (k >> j) & 1 else -1 for j in range(len(g))] for k in range(2 ** len(g))])
        p = float((np.abs((flips * g).mean(1)) >= abs(g.mean()) - 1e-15).mean()) if len(g) > 1 else float("nan")
        pr = {k: float(np.mean([per[s]["prediction_r"][t][k] for s in subs])) for k in ("image_only", "v1_only", "image_plus_v1")}
        summ[t] = {"mean_gain": float(g.mean()), "subjects_positive": int((g > 0).sum()), "signflip_p": p, **pr}
        L.append(f"| V1→{t} | {pr['image_only']:.3f} | {pr['v1_only']:.3f} | {pr['image_plus_v1']:.3f} | "
                 f"{g.mean():+.4f} | {(g > 0).sum()}/{len(g)} | {p:.4f} |")
    save_json({"per_subject": per, "summary": summ}, os.path.join(OUT, "image_control.json"))
    open(os.path.join(OUT, "image_control.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    subs = [int(a) for a in sys.argv[1:] if a.isdigit()] or SUBJECTS
    rng = np.random.default_rng(0)
    per, failed = {}, {}
    for s in subs:
        try:
            per[s] = run_subject(s, rng)
            print(f"subj{s:02d} stage7 done", flush=True)
        except Exception as e:
            failed[s] = f"{type(e).__name__}: {e}"
            print(f"subj{s:02d} FAILED: {failed[s]}", flush=True)
            traceback.print_exc()
    if per:
        summarize(per)
    if failed:
        print("\nFAILED SUBJECTS (send this to Claude):")
        for s, m in failed.items():
            print(f"  subj{s:02d}: {m}")


if __name__ == "__main__":
    main()
