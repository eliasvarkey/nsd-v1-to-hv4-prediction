"""Stage 2: neural networks predicting hV4 from V1, per NSD subject (needs PyTorch).

Two architectures, identical except for the activation:
  mlp_relu   : hidden layers with ReLU (nonlinear)
  mlp_linear : the same layers with no activation (a deep *linear* network; capacity control)
Hyperparameters (width, weight decay, dropout) are selected on an inner validation split carved
out of the training images; the test images are never used for selection or early stopping.
The selected configuration is then trained with 10 seeds. Reported: per-seed test r and the
seed-averaged per-vertex r (used in the statistics stage).
Usage: python scripts/nsd/02_networks.py [subject numbers...]
"""
import itertools, os, sys, time
import numpy as np
import torch
import torch.nn as nn
from common import Standardizer, colwise_r, get_split, load_subject, save_json, subj_dir, SUBJECTS

torch.set_num_threads(max(1, os.cpu_count() - 1))
SEEDS = list(range(10))
GRID = {"hidden": [(512,), (1024, 512)], "weight_decay": [1e-4, 1e-2, 1e-1], "dropout": [0.0]}
LR, BATCH, MAX_EPOCHS, PATIENCE, INNER_VAL = 1e-3, 128, 200, 15, 0.15


def build(din, dout, hidden, dropout, act):
    layers, dims = [], [din, *hidden]
    for a, b in zip(dims[:-1], dims[1:]):
        layers.append(nn.Linear(a, b))
        if act == "relu":
            layers.append(nn.ReLU())
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(dims[-1], dout))
    return nn.Sequential(*layers)


def train(Xf, Yf, Xv, Yv, cfg, act, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    net = build(Xf.shape[1], Yf.shape[1], cfg["hidden"], cfg["dropout"], act)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=cfg["weight_decay"])
    Xf_t, Yf_t = torch.tensor(Xf, dtype=torch.float32), torch.tensor(Yf, dtype=torch.float32)
    Xv_t = torch.tensor(Xv, dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)
    best, best_state, bad, best_epoch = -np.inf, None, 0, 0
    for ep in range(MAX_EPOCHS):
        net.train()
        for idx in torch.randperm(len(Xf_t), generator=g).split(BATCH):
            opt.zero_grad()
            loss = ((net(Xf_t[idx]) - Yf_t[idx]) ** 2).mean()
            loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            score = colwise_r(Yv, net(Xv_t).numpy().astype(np.float64)).mean()
        if score > best:
            best, bad, best_epoch = score, 0, ep
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    net.load_state_dict(best_state); net.eval()
    return net, float(best), best_epoch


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
    sx, sy = Standardizer().fit(X[itr]), Standardizer().fit(Y[itr])
    Xf, Yf, Xv, Yv = sx(X[itr]), sy(Y[itr]), sx(X[iv]), sy(Y[iv])
    Xte = sx(X[te])
    Yte = Standardizer().fit(Y[tr])(Y[te])   # same test scaling as stage 1 (r is scale-invariant)
    out = os.path.join(subj_dir(s), "stage2"); os.makedirs(out, exist_ok=True)
    res = {"subject": s, "grid": GRID, "lr": LR, "batch": BATCH, "patience": PATIENCE,
           "inner_val_fraction": INNER_VAL, "optimizer": "AdamW"}
    for act in ("relu", "linear"):
        name = f"mlp_{act}"
        search = []
        for h, wd, do in itertools.product(*GRID.values()):
            cfg = {"hidden": h, "weight_decay": wd, "dropout": do}
            _, val_r, ep = train(Xf, Yf, Xv, Yv, cfg, act, seed=0)
            search.append({**cfg, "inner_val_r": val_r, "best_epoch": ep})
            print(f"  subj{s:02d} {name} {cfg} inner-val r={val_r:.4f}", flush=True)
        best_cfg = max(search, key=lambda c: c["inner_val_r"])
        cfg = {k: best_cfg[k] for k in GRID}
        preds, seed_r = [], []
        for sd in SEEDS:
            net, _, _ = train(Xf, Yf, Xv, Yv, cfg, act, seed=sd)
            P = predict(net, Xte)
            preds.append(P); seed_r.append(float(colwise_r(Yte, P).mean()))
        r_per_seed = np.stack([colwise_r(Yte, P) for P in preds])        # (seeds, vertices)
        np.save(os.path.join(out, f"r_{name}_per_seed.npy"), r_per_seed.astype(np.float32))
        np.save(os.path.join(out, f"r_{name}.npy"), r_per_seed.mean(0).astype(np.float32))
        np.save(os.path.join(out, f"pred_{name}_seed0.npy"), preds[0].astype(np.float32))
        res[name] = {"search": search, "selected": cfg, "test_mean_r_per_seed": seed_r,
                     "test_mean_r_seed_avg": float(r_per_seed.mean())}
        print(f"subj{s:02d} {name} selected {cfg}; test mean r over seeds "
              f"{np.mean(seed_r):.4f} ± {np.std(seed_r):.4f}", flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    save_json(res, os.path.join(out, "results.json"))


if __name__ == "__main__":
    subs = [int(a) for a in sys.argv[1:] if a.isdigit()] or SUBJECTS
    for s in subs:
        run_subject(s)
