"""Extract V1, V2, V3, hV4 vertices from the Algonauts 2023 (NSD) training fMRI.

For each subject, reads lh/rh_training_fmri.npy and the prf-visualrois masks
(challenge space), and writes data/nsd/subjXX/early_visual.npz containing:
  V1, V2, V3, hV4 : float32 arrays (n_images, n_vertices), lh then rh vertices
  <roi>_hemi      : 0 = lh, 1 = rh for each vertex column
  <roi>_index     : column index into the original hemisphere file
Ventral and dorsal subdivisions (e.g. V1v + V1d) are merged into one area.
After writing, the file is reloaded and checked column-by-column against the source.
Usage: python3 scripts/nsd/00_extract_early_visual.py [--delete-source]
"""
import sys, os
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "data", "nsd")
AREAS = {"V1": ["V1v", "V1d"], "V2": ["V2v", "V2d"], "V3": ["V3v", "V3d"], "hV4": ["hV4"]}

def extract(subj, delete_source=False):
    d = os.path.join(ROOT, f"subj{subj:02d}")
    out = os.path.join(d, "early_visual.npz")
    mapping = np.load(os.path.join(d, "roi_masks", "mapping_prf-visualrois.npy"), allow_pickle=True).item()
    name_to_id = {v: k for k, v in mapping.items()}
    fmri = {h: np.load(os.path.join(d, "training_fmri", f"{h}_training_fmri.npy"), mmap_mode="r") for h in ("lh", "rh")}
    masks = {h: np.load(os.path.join(d, "roi_masks", f"{h}.prf-visualrois_challenge_space.npy")) for h in ("lh", "rh")}
    arrays = {}
    for area, parts in AREAS.items():
        ids = [name_to_id[p] for p in parts]
        cols, hemi, idx = [], [], []
        for hi, h in enumerate(("lh", "rh")):
            sel = np.where(np.isin(masks[h], ids))[0]
            cols.append(np.asarray(fmri[h][:, sel], dtype=np.float32))
            hemi.append(np.full(sel.size, hi, dtype=np.int8))
            idx.append(sel.astype(np.int32))
        arrays[area] = np.concatenate(cols, axis=1)
        arrays[f"{area}_hemi"] = np.concatenate(hemi)
        arrays[f"{area}_index"] = np.concatenate(idx)
    np.savez(out, **arrays)
    # verify
    chk = np.load(out)
    for area in AREAS:
        X, hemi, idx = chk[area], chk[f"{area}_hemi"], chk[f"{area}_index"]
        for hi, h in enumerate(("lh", "rh")):
            m = hemi == hi
            assert np.array_equal(X[:, m], np.asarray(fmri[h][:, idx[m]])), f"mismatch {subj} {area} {h}"
        assert not np.isnan(X).any()
    shapes = {a: chk[a].shape for a in AREAS}
    print(f"subj{subj:02d} OK {shapes}", flush=True)
    del fmri
    if delete_source:
        for h in ("lh", "rh"):
            os.remove(os.path.join(d, "training_fmri", f"{h}_training_fmri.npy"))
        os.rmdir(os.path.join(d, "training_fmri"))

if __name__ == "__main__":
    delete = "--delete-source" in sys.argv
    subs = [int(a) for a in sys.argv[1:] if a.isdigit()] or range(1, 9)
    for s in subs:
        extract(s, delete)
