"""Stage 2c (audit fix): stage 2b with a WIDER hyperparameter grid.

In stage 2b the selected learning rate (3e-4) and weight decay (0.1) were at the edges of their
grids for most subjects, so the networks may have been under-tuned. This run extends both ranges
(lr 1e-3 down to 3e-5, weight decay 0.1 up to 3.0) and flags any remaining edge hits. Everything else is
identical to stage 2b (selection on an inner split, refit on all training images, 10 seeds).

Original stage 2b description:
Stage 2b (revision): MLPs with the training-data gap closed.

Why: in stage 2 the linear MLP (no activation, so the same function class as ridge) scored
below ridge on every subject. Two likely causes: (1) the MLPs were fit on 85% of the training
images (15% held out for early stopping) while ridge used 100%; (2) one learning rate only.
Fix: select width, weight decay, learning rate AND the number of epochs on the inner split,
then refit each seed on ALL training images for that fixed number of epochs. Test images are
never used for selection or stopping. The (1024, 512) width is dropped: it lost to (512,) for
every subject and activation in stage 2.
If mlp_linear now matches ridge, the MLP comparison is fair; if not, report it as underfitting.
Outputs: outputs_nsd/subjXX/stage2b/results.json and per-vertex r arrays.
Usage: python scripts/nsd/02b_networks_refit.py [subject numbers...]
"""
import itertools, json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
from common import Standardizer, colwise_r, get_split, load_subject, save_json, subj_dir, SUBJECTS

torch.set_num_threads(max(1, os.cpu_count() - 1))
SEEDS = list(range(10))
GRID = {"hidden": [(512,)], "weight_decay": [1e-1, 3e-1, 1.0, 3.0], "lr": [1e-3, 3e-4, 1e-4, 3e-5]}
BATCH, MAX_EPOCHS, PATIENCE, INNER_VAL = 128, 400, 20, 0.15


def build(din, dout, hidden, act):
    layers, dims = [], [din, *hidden]
    for a, b in zip(dims[:-1], dims[1:]):
        layers.append(nn.Linear(a, b))
        if act == "relu":
            layers.append(nn.ReLU())
    layers.append(nn.Linear(dims[-1], dout))
    return nn.Sequential(*layers)


def train(Xf, Yf, cfg, act, seed, Xv=None, Yv=None, epochs=None):
    """With (Xv, Yv): early stopping on the inner split, returns best epoch count.
    With epochs: trains for exactly that many epochs, no validation data used."""
    torch.manual_seed(seed); np.random.seed(seed)
    net = build(Xf.shape[1], Yf.shape[1], cfg["hidden"], act)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    Xf_t, Yf_t = torch.tensor(Xf, dtype=torch.float32), torch.tensor(Yf, dtype=torch.float32)
    Xv_t = None if Xv is None else torch.tensor(Xv, dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)
    best, best_ep, bad = -np.inf, 0, 0
    n_ep = MAX_EPOCHS if epochs is None else epochs
    for ep in range(n_ep):
        net.train()
        for idx in torch.randperm(len(Xf_t), generator=g).split(BATCH):
            opt.zero_grad()
            ((net(Xf_t[idx]) - Yf_t[idx]) ** 2).mean().backward()
            opt.step()
        if Xv is None:
            continue
        net.eval()
        with torch.no_grad():
            score = colwise_r(Yv, net(Xv_t).numpy().astype(np.float64)).mean()
        if score > best:
            best, best_ep, bad = score, ep + 1, 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    net.eval()
    return net, float(best), best_ep


def predict(net, X):
    with torch.no_grad():
        return net(torch.tensor(X, dtype=torch.float32)).numpy().astype(np.float64)


def run_subject(s):
    t0 = time.time()
    d = load_subject(s)
    X, Y = d["V1"], d["hV4"]
    tr, te = get_split(s, len(X))
    rng = np.random.default_rng(100 + s)
    perm = rng.permutation(tr)
    n_val = int(round(INNER_VAL * tr.size))
    iv, itr = np.sort(perm[:n_val]), np.sort(perm[n_val:])
    # selection: standardize on the inner-train part only
    sx_i, sy_i = Standardizer().fit(X[itr]), Standardizer().fit(Y[itr])
    Xi, Yi, Xv, Yv = sx_i(X[itr]), sy_i(Y[itr]), sx_i(X[iv]), sy_i(Y[iv])
    # final refit: standardize on all training images
    sx, sy = Standardizer().fit(X[tr]), Standardizer().fit(Y[tr])
    Xtr, Ytr, Xte, Yte = sx(X[tr]), sy(Y[tr]), sx(X[te]), sy(Y[te])
    ridge_ref = None
    p1 = os.path.join(subj_dir(s), "stage1", "results.json")
    if os.path.exists(p1):
        ridge_ref = json.load(open(p1))["test_mean_r"]["ridge"]
    out = os.path.join(subj_dir(s), "stage2c"); os.makedirs(out, exist_ok=True)
    res = {"subject": s, "grid": GRID, "batch": BATCH, "patience": PATIENCE, "max_epochs": MAX_EPOCHS,
           "inner_val_fraction": INNER_VAL, "optimizer": "AdamW", "refit_on_full_train": True,
           "ridge_reference": ridge_ref}
    for act in ("relu", "linear"):
        name = f"mlp_{act}"
        search = []
        for h, wd, lr in itertools.product(*GRID.values()):
            cfg = {"hidden": h, "weight_decay": wd, "lr": lr}
            _, val_r, ep = train(Xi, Yi, cfg, act, seed=0, Xv=Xv, Yv=Yv)
            search.append({**cfg, "inner_val_r": val_r, "best_epoch": ep, "hit_max_epochs": ep >= MAX_EPOCHS})
            print(f"  subj{s:02d} {name} {cfg} inner-val r={val_r:.4f} epochs={ep}", flush=True)
        best_cfg = max(search, key=lambda c: c["inner_val_r"])
        cfg = {k: best_cfg[k] for k in GRID}
        # more data per epoch on the full set -> scale the epoch count by the size ratio, at least 1
        n_epochs = max(1, int(round(best_cfg["best_epoch"] * itr.size / tr.size)))
        preds, seed_r = [], []
        for sd in SEEDS:
            net, _, _ = train(Xtr, Ytr, cfg, act, seed=sd, epochs=n_epochs)
            P = predict(net, Xte)
            preds.append(P); seed_r.append(float(colwise_r(Yte, P).mean()))
        r_per_seed = np.stack([colwise_r(Yte, P) for P in preds])
        np.save(os.path.join(out, f"r_{name}_per_seed.npy"), r_per_seed.astype(np.float32))
        np.save(os.path.join(out, f"r_{name}.npy"), r_per_seed.mean(0).astype(np.float32))
        edge = [k for k in ("weight_decay", "lr") if cfg[k] in (GRID[k][0], GRID[k][-1])]
        res[name] = {"search": search, "selected": cfg, "refit_epochs": n_epochs, "grid_edge": edge,
                     "hit_max_epochs": bool(best_cfg["hit_max_epochs"]),
                     "test_mean_r_per_seed": seed_r, "test_mean_r_seed_avg": float(r_per_seed.mean())}
        ref = f" (ridge {ridge_ref:.4f})" if ridge_ref is not None else ""
        print(f"subj{s:02d} {name} selected {cfg}, refit {n_epochs} epochs on all training images; "
              f"test mean r {np.mean(seed_r):.4f} ± {np.std(seed_r):.4f}{ref} edge={edge}", flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    save_json(res, os.path.join(out, "results.json"))


if __name__ == "__main__":
    subs = [int(a) for a in sys.argv[1:] if a.isdigit()] or SUBJECTS
    for s in subs:
        run_subject(s)
