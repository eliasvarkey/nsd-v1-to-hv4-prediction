"""Figures for the V1 -> V2/V3/hV4 paper (scripts/nsd/09_figures.py). Reads only the saved result files in outputs_nsd/.

Writes, for each figure, PDF, PNG, SVG and a 300-dpi LZW TIFF (PLOS ONE requires TIFF or EPS) to outputs_nsd/figures/.
Usage: python scripts/nsd/09_figures.py [results_dir] [output_dir]

Fig 1  study design (A), model comparison for V1 -> hV4 (B, C)
Fig 2  kernel ridge gain across V2, V3, hV4 (A), after global signal regression (B), after removing image-driven
       variance (C); panel D (gain as a share of ridge's unexplained variance) is drawn only when
       outputs_nsd/headroom_fine.json exists (made by 11_headroom_fine.py)
Fig 3  gain versus training-set size        Fig 4  image information beyond V1        S1 Fig  vim-1 replication
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image

D = sys.argv[1] if len(sys.argv) > 1 else "outputs_nsd"
OUTD = sys.argv[2] if len(sys.argv) > 2 else os.path.join(D, "figures")
os.makedirs(OUTD, exist_ok=True)
# Arial where installed (macOS, Windows), else its metric-compatible twin Liberation Sans, else DejaVu Sans.
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.7, "xtick.major.width": 0.7,
                     "ytick.major.width": 0.7, "xtick.direction": "out", "ytick.direction": "out",
                     "axes.titleweight": "normal", "pdf.fonttype": 42, "svg.fonttype": "none"})
# Okabe-Ito colours (colour-blind safe); one colour per model in every figure.
C = {"ridge": "#000000", "krr": "#D55E00", "lin": "#0072B2", "relu": "#CC79A7", "grey": "#9a9a9a"}
SUB = [str(s) for s in range(1, 9)]
AREAS = ["V2", "V3", "hV4"]
F = json.load(open(os.path.join(D, "fine_ridge_check.json")))
P = F["per_subject"]
B = json.load(open(os.path.join(D, "image_banded.json")))["per_subject"]
M = {s: json.load(open(os.path.join(D, f"subj0{s}", "stage2d", "results.json"))) for s in SUB}
HF = os.path.join(D, "headroom_fine.json")
H = json.load(open(HF))["per_subject"] if os.path.exists(HF) else None
FIGS = {}


def save(fig, name):
    for ext in ("pdf", "png", "svg"):
        fig.savefig(os.path.join(OUTD, f"{name}.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.03)
    Image.open(os.path.join(OUTD, f"{name}.png")).convert("RGB").save(
        os.path.join(OUTD, f"{name}.tif"), compression="tiff_lzw", dpi=(300, 300))
    FIGS[name] = fig
    plt.close(fig)


def mean_sem(a):
    a = np.asarray(a, float)
    return a.mean(0), a.std(0, ddof=1) / np.sqrt(a.shape[0])


def letter(ax, txt, dx=-0.15, dy=1.07):
    ax.text(dx, dy, txt, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def box(ax, x, y, w, h, text=None, fc="white", ec="black", lw=0.8, fs=7, round_=1.2, ha="center", tx=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={round_}", fc=fc, ec=ec, lw=lw))
    if text:
        ax.text(x + w / 2 if ha == "center" else x + tx, y + h / 2, text, ha=ha, va="center", fontsize=fs,
                linespacing=1.15)


def arrow(ax, x0, x1, y):
    ax.annotate("", xy=(x1, y), xytext=(x0, y), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="black", shrinkA=0, shrinkB=0))


# ---------- Figure 1: study design (A) and model comparison, V1 -> hV4 (B, C) ----------
models = [("Ridge", [P[s]["main"]["hV4"]["ridge_fine"] for s in SUB], C["ridge"]),
          ("Kernel ridge\n(RBF)", [P[s]["main"]["hV4"]["krr"] for s in SUB], C["krr"]),
          ("Linear\nnetwork", [M[s]["mlp_linear"]["test_mean_r_seed_avg"] for s in SUB], C["lin"]),
          ("ReLU\nnetwork", [M[s]["mlp_relu"]["test_mean_r_seed_avg"] for s in SUB], C["relu"])]
ridge = np.array(models[0][1])
fig = plt.figure(figsize=(6.9, 5.2))
gs = fig.add_gridspec(2, 2, height_ratios=[0.95, 1.15], width_ratios=[1.15, 1], hspace=0.38, wspace=0.42)
s0 = fig.add_subplot(gs[0, :])
s0.set_xlim(0, 100); s0.set_ylim(0, 40); s0.axis("off")
letter(s0, "A", dx=-0.012, dy=1.0)
yc = 27                                                         # centre line of the pipeline
box(s0, 2.5, yc - 6.5, 16.5, 13, "Natural scene\nimage")
arrow(s0, 19.4, 23.6, yc)
box(s0, 24, yc - 6.5, 17.5, 13, "V1 responses\n(fMRI vertices)")
arrow(s0, 41.9, 46.1, yc)
s0.add_patch(FancyBboxPatch((46.5, 8.6), 30, 29.9, boxstyle="round,pad=0,rounding_size=1.2", fc="#f3f3f3", ec="#777777", lw=0.8))
s0.text(61.5, 35.6, "Model", ha="center", va="center", fontsize=7)
for k, (lab, col) in enumerate([("Ridge", C["ridge"]), ("Kernel ridge (RBF)", C["krr"]),
                                ("Linear network", C["lin"]), ("ReLU network", C["relu"])]):
    yy = 29.3 - 4.9 * k
    box(s0, 48, yy, 26.6, 4.1, None, fc="white", ec="#bbbbbb", lw=0.6, round_=0.6)
    s0.add_patch(Rectangle((48, yy), 2.4, 4.1, fc=col, ec="none"))
    s0.text(51.4, yy + 2.05, lab, ha="left", va="center", fontsize=7)
s0.text(61.5, 11.7, "also tested: reduced-rank ridge,\ncomposed chain", ha="center", va="center", fontsize=7, color="#555555", linespacing=1.15)
arrow(s0, 76.9, 81.1, yc)
for k, lab in enumerate(["V2 responses", "V3 responses", "hV4 responses"]):
    box(s0, 81.5, 33.0 - 8.2 * k, 17.5, 6.2, lab)
s0.add_patch(Rectangle((2.5, 0.2), 77.0, 6.4, fc="#e6e6e6", ec="black", lw=0.8))
s0.text(41.0, 3.4, "80% of images: fit models, choose settings by 5-fold cross-validation", ha="center", va="center", fontsize=7)
s0.add_patch(Rectangle((79.5, 0.2), 19.5, 6.4, fc="white", ec="black", lw=0.8))
s0.text(89.25, 3.4, "20%: scored once", ha="center", va="center", fontsize=7)
a = fig.add_subplot(gs[1, 0]); b = fig.add_subplot(gs[1, 1])
x = np.arange(len(models))
vals = np.array([m[1] for m in models])                       # (models, subjects)
for j in range(len(SUB)):
    a.plot(x, vals[:, j], color=C["grey"], lw=0.6, alpha=0.7, zorder=1)
for i, (name, v, col) in enumerate(models):
    a.scatter(np.full(len(v), i), v, s=12, color=col, zorder=2, edgecolor="white", linewidth=0.4)
a.set_xticks(x); a.set_xticklabels([m[0] for m in models])
a.set_xlim(-0.4, 3.4)
a.set_ylabel("Test accuracy (mean r)")
a.set_title("V1 → hV4; each line is one subject", loc="left", pad=4)
letter(a, "B")
diffs = [(name, np.array(v) - ridge, col) for name, v, col in models[1:]]
for i, (name, d, col) in enumerate(diffs):
    jitter = np.linspace(-0.12, 0.12, len(d))
    b.scatter(i + jitter, d, s=12, color=col, edgecolor="white", linewidth=0.4, zorder=2)
    b.errorbar(i + 0.3, d.mean(), yerr=d.std(ddof=1) / np.sqrt(len(d)), fmt="o", color="black", ms=3.5, lw=0.9, capsize=2, zorder=3)
b.annotate(f"+{diffs[0][1].mean():.4f}", (0.3, diffs[0][1].mean()), xytext=(7, 0), textcoords="offset points", va="center", fontsize=7)
b.axhline(0, color="black", lw=0.7, ls="--")
b.set_xticks(range(len(diffs))); b.set_xticklabels(["Kernel ridge\n(RBF)", "Linear\nnetwork", "ReLU\nnetwork"])
b.set_ylabel("Difference from ridge (Δr)")
b.set_title("Each model minus ridge", loc="left", pad=4)
b.set_xlim(-0.5, len(diffs) - 0.1)
letter(b, "C")
save(fig, "fig1_model_comparison")

# ---------- Figure 2: hierarchy, raw / GSR / image removed (and headroom share when available) ----------
conds = [("main", "All data"), ("gsr", "Global signal removed"), ("image", "Image-predicted part removed")]
gains = {k: np.array([[P[s][k][t]["gain_fine"] for t in AREAS] for s in SUB]) for k, _ in conds}
ymax = max(g.max() for g in gains.values()) * 1.06
if H is None:
    fig, axs = plt.subplots(1, 3, figsize=(6.9, 2.5), sharey=True, gridspec_kw={"wspace": 0.12})
    axs = list(axs)
else:
    fig, axm = plt.subplots(2, 2, figsize=(6.9, 5.0), gridspec_kw={"hspace": 0.5, "wspace": 0.3})
    axs = [axm[0, 0], axm[0, 1], axm[1, 0]]
for k, (ax, (key, title)) in enumerate(zip(axs, conds)):
    g = gains[key]
    for row in g:
        ax.plot(range(3), row, color=C["grey"], lw=0.6, alpha=0.8, marker="o", ms=2.2, zorder=1)
    m, se = mean_sem(g)
    ax.errorbar(range(3), m, yerr=se, color=C["krr"], lw=1.6, marker="o", ms=4, capsize=2.5, zorder=3)
    ax.axhline(0, color="black", lw=0.7, ls="--")
    ax.set_xticks(range(3)); ax.set_xticklabels(["V1→V2", "V1→V3", "V1→hV4"])
    ax.set_xlim(-0.35, 2.35); ax.set_ylim(-0.0003, ymax)
    ax.set_title(title, loc="left", pad=4)
    letter(ax, "ABC"[k], dx=-0.2 if H is not None else -0.16)
if H is None:
    axs[0].set_ylabel("Kernel ridge − ridge (Δr)")
else:
    axs[0].set_ylabel("Kernel ridge − ridge (Δr)"); axs[2].set_ylabel("Kernel ridge − ridge (Δr)")
    axd = axm[1, 1]
    sh = 100 * np.array([[H[f"subj0{s}"][t]["share_fine"] for t in AREAS] for s in SUB])
    for row in sh:
        axd.plot(range(3), row, color=C["grey"], lw=0.6, alpha=0.8, marker="o", ms=2.2, zorder=1)
    m, se = mean_sem(sh)
    axd.errorbar(range(3), m, yerr=se, color=C["krr"], lw=1.6, marker="o", ms=4, capsize=2.5, zorder=3)
    axd.axhline(0, color="black", lw=0.7, ls="--")
    axd.set_xticks(range(3)); axd.set_xticklabels(["V1→V2", "V1→V3", "V1→hV4"]); axd.set_xlim(-0.35, 2.35)
    axd.set_ylabel("Gain as % of ridge's\nunexplained variance")
    axd.set_title("Gain relative to room for improvement", loc="left", pad=4)
    letter(axd, "D", dx=-0.2)
save(fig, "fig2_hierarchy")

# ---------- Figure 3: data scaling ----------
fr = ["0.1", "0.25", "0.5", "1.0"]
g = np.array([[P[s]["scaling"][f] for f in fr] for s in SUB])
xs = np.array([float(f) for f in fr]) * 100
fig, ax = plt.subplots(figsize=(3.3, 2.6))
for row in g:
    ax.plot(xs, row, color=C["grey"], lw=0.6, alpha=0.8, marker="o", ms=2.2)
m, se = mean_sem(g)
ax.errorbar(xs, m, yerr=se, color=C["krr"], lw=1.6, marker="o", ms=4, capsize=2.5, zorder=3)
ax.axhline(0, color="black", lw=0.7, ls="--")
ax.set_xscale("log"); ax.set_xticks(xs); ax.set_xticklabels(["10%", "25%", "50%", "100%"])
ax.minorticks_off(); ax.set_xlim(7.5, 135)
ax.set_xlabel("Fraction of training images used")
ax.set_ylabel("Kernel ridge − ridge (Δr)")
ax.set_title("V1 → hV4", loc="left", pad=4)
save(fig, "fig3_scaling")

# ---------- Figure 4: image features vs V1 ----------
fig, (a, b) = plt.subplots(1, 2, figsize=(6.9, 2.6), gridspec_kw={"wspace": 0.4})
w = 0.26
for k, (lab, col, key) in enumerate([("Image only", C["grey"], "image_only"), ("V1 only", C["ridge"], "v1_only"),
                                     ("Image + V1", C["lin"], "image_plus_v1")]):
    arr = np.array([[B[s][t][key] for t in AREAS] for s in SUB])
    m, se = mean_sem(arr)
    a.bar(np.arange(3) + (k - 1) * w, m, w * 0.92, yerr=se, color=col, label=lab,
          error_kw={"lw": 0.8, "capsize": 1.8})
a.set_xticks(range(3)); a.set_xticklabels(AREAS)
a.set_ylabel("Test accuracy (mean r)")
a.set_ylim(0, 1.0)
a.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0), handlelength=1.0, columnspacing=0.8, handletextpad=0.4)
a.set_title("Predicting each area", loc="left", pad=14)
letter(a, "A", dy=1.17)
u = np.array([[B[s][t]["image_plus_v1"] - B[s][t]["v1_only"] for t in AREAS] for s in SUB])
for row in u:
    b.plot(range(3), row, color=C["grey"], lw=0.6, alpha=0.8, marker="o", ms=2.2)
m, se = mean_sem(u)
b.errorbar(range(3), m, yerr=se, color=C["lin"], lw=1.6, marker="o", ms=4, capsize=2.5, zorder=3)
b.axhline(0, color="black", lw=0.7, ls="--")
b.set_xticks(range(3)); b.set_xticklabels(AREAS); b.set_xlim(-0.35, 2.35)
b.set_ylabel("(Image + V1) − V1 only (Δr)")
b.set_title("Information the image adds beyond V1", loc="left", pad=14)
letter(b, "B", dy=1.17)
save(fig, "fig4_image_features")

# ---------- Figure S1: vim-1 replication ----------
V = F["vim1"]
fig, ax = plt.subplots(figsize=(3.3, 2.5))
for k, (subj, mk) in enumerate([("S1", "o"), ("S2", "s")]):
    gs_ = [V[subj][t]["gain_fine"] for t in ("V2", "V3", "V4")]
    lo = [V[subj][t]["gain_fine"] - V[subj][t]["ci95"][0] for t in ("V2", "V3", "V4")]
    hi = [V[subj][t]["ci95"][1] - V[subj][t]["gain_fine"] for t in ("V2", "V3", "V4")]
    ax.errorbar(np.arange(3) + (k - 0.5) * 0.18, gs_, yerr=[lo, hi], fmt=mk, ms=4, color=C["krr"] if k == 0 else C["lin"],
                capsize=2, lw=0.9, label=f"vim-1 {subj}")
ax.axhline(0, color="black", lw=0.7, ls="--")
ax.set_xticks(range(3)); ax.set_xticklabels(["V1→V2", "V1→V3", "V1→V4"]); ax.set_xlim(-0.45, 2.45)
ax.set_ylabel("Kernel ridge − ridge (Δr)")
ax.legend(frameon=False, loc="upper left")
save(fig, "figS1_vim1")

# ---------- Figure 5: resolution of the ridge penalty grid (simulation with a linear truth, and NSD V1 -> hV4) ----------
# Needs outputs_nsd/grid_simulation.json (made by 10_grid_simulation.py).
GS = os.path.join(D, "grid_simulation.json")
if os.path.exists(GS):
    sim = np.array([[r["gain_vs_coarse"], r["gain_vs_fine"]] for r in json.load(open(GS))["runs"]])
    nsd = np.array([[P[s]["main"]["hV4"]["gain_coarse"], P[s]["main"]["hV4"]["gain_fine"]] for s in SUB])
    fig, axs = plt.subplots(1, 2, figsize=(5.0, 2.7), sharey=True, gridspec_kw={"wspace": 0.1})
    for ax, g, ttl in ((axs[0], sim, "Simulation: exactly linear truth"), (axs[1], nsd, "NSD data: V1 → hV4")):
        for row in g:
            ax.plot([0, 1], row, color=C["grey"], lw=0.6, alpha=0.8, marker="o", ms=2.2)
        m, se = mean_sem(g)
        ax.errorbar([0, 1], m, yerr=se, color=C["krr"], lw=1.6, marker="o", ms=4, capsize=2.5, zorder=3)
        ax.axhline(0, color="black", lw=0.7, ls="--")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Coarse\n(22 values)", "Fine\n(281 values)"]); ax.set_xlim(-0.4, 1.4)
        ax.set_xlabel("Penalty grid used for ridge")
        ax.set_title(ttl, loc="left", pad=4)
    axs[0].set_ylabel("Kernel ridge − ridge (Δr)")
    letter(axs[0], "A", dx=-0.3); letter(axs[1], "B", dx=-0.1)
    save(fig, "fig5_grid_resolution")
print("done", sorted(os.listdir(OUTD)))
