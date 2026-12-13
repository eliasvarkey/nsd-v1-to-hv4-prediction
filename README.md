# Cross-area prediction from V1 in human visual cortex (NSD)

Code, per-subject results and figure scripts for:

Varkey, E., Kasem, N. and Renta, M. *Finely Tuned Ridge Regression Captures Most Cross-Area Predictability from V1 to Later Visual Cortex in fMRI.* Manuscript under submission.

The study asks whether nonlinear models are needed to predict V2, V3 and hV4 responses from V1 responses. It compares finely tuned ridge regression with RBF kernel ridge regression, reduced-rank ridge, a composed V1 to V2 to V3 to hV4 chain and neural networks. The main analysis uses 8 subjects from the Natural Scenes Dataset (NSD), and the comparison is checked in 2 vim-1 subjects.

## What is here

| Path | Contents |
|---|---|
| `scripts/nsd/` | All analysis code, numbered in the order it was run |
| `outputs_nsd/*.json`, `outputs_nsd/*.md` | Summary results across subjects |
| `outputs_nsd/subjNN/` | Per-subject results (`stage*/results.json`) and the fixed train/test split (`split.npz`) |
| `outputs_nsd/figures/` | The paper's figures as PNG and PDF |
| `environment-lock.yml` | The conda environment the analyses ran in |

No NSD or vim-1 data are included. The large prediction arrays are not included either; they are recreated by running the scripts.

## Data

- **NSD** (Allen et al., 2022), as released for the Algonauts 2023 Challenge (https://algonautsproject.com/). Place it under `data/nsd/subjNN/` (`training_fmri/` and `roi_masks/`). `04_stats.py` also reads the NSD noise-ceiling maps from `data/nsd/ncsnr/subjNN_{lh,rh}.ncsnr.mgh`. Use of NSD requires agreeing to its Data Access Agreement.
- **vim-1** (Kay et al., 2008), from CRCNS (https://crcns.org). Place `EstimatedResponses.mat` under `data/vim1/S1/` and `data/vim1/S2/`.

## How to run

Run from the repository root with the environment active.

```
conda env create -f environment-lock.yml
conda activate v1v4sd
python scripts/nsd/00_extract_early_visual.py    # V1, V2, V3, hV4 vertices per subject
python scripts/nsd/01_linear_and_kernel.py       # ridge, kernel ridge, reduced-rank ridge, composed chain
python scripts/nsd/02_networks.py                # neural networks (02b, 02c, 02d are the refits described in the paper)
python scripts/nsd/03_hierarchy_and_scaling.py   # V2, V3, hV4 targets and training-set size
python scripts/nsd/04_stats.py                   # statistics, noise ceiling, headroom
python scripts/nsd/05_shared_noise_control.py    # global signal regression
python scripts/nsd/06_vim1_replication.py        # vim-1
python scripts/nsd/07_image_control.py           # image-feature control (07b: banded version)
python scripts/nsd/08_fine_ridge_check.py        # finely tuned ridge (281 penalties)
python scripts/nsd/10_grid_simulation.py         # simulation of the ridge penalty grid
python scripts/nsd/11_headroom_fine.py           # headroom share against the finely tuned ridge
python scripts/nsd/12_nested_cv.py               # confirmatory nested cross-validation, V1 -> hV4 (settings frozen in advance)
python scripts/nsd/09_figures.py                 # figures, from the saved results only
```

`run_revision.sh` and `run_final_fixes.sh` in `scripts/nsd/` list the order of the later reruns. Every choice (standardization, penalty, rank, kernel width, network settings) is fit on training images only. Some search grids were refined after first test scores had been computed, as described in the paper; `12_nested_cv.py`, committed before it was run, re-tests the main V1 to hV4 comparison with every setting fixed in advance (results in `outputs_nsd/nested_cv.md`).

To redraw the figures without any data, run `python scripts/nsd/09_figures.py outputs_nsd`. The figures in the paper were drawn with matplotlib 3.11.2 (`pip install matplotlib==3.11.2`); that version is not the one pinned in `environment-lock.yml`, which is the analysis environment.

## Use of AI tools

ChatGPT (OpenAI; GPT-4o, GPT-4.5 and GPT-4.1, 2025) was used in short chat sessions for help with early versions of the code for the ridge regression and neural network models, which the author used as a starting point. The author reviewed this code, then used Claude (Anthropic; Opus 4.5, Opus 5, Opus 5.5 and Sonnet 5.5) to refine it and to extend the analysis and plotting code. The author directed the content, reviewed and ran all code, and checked that each analysis does what the paper describes. No AI tool was used to create or alter data.

## Expected results

A full run should reproduce these values (mean across the 8 NSD subjects, V1 to hV4), which are also saved in `outputs_nsd/`:

- Finely tuned ridge test correlation: 0.657
- Kernel ridge advantage over finely tuned ridge: 0.0030 (positive in 8 of 8 subjects)
- Advantage by target: V2 0.0006, V3 0.0014, hV4 0.0030
- Nested cross-validation advantage: 0.0031, positive in 40 of 40 outer folds (`outputs_nsd/nested_cv.md`)

## License and citation

MIT License (see `LICENSE`). Citation details are in `CITATION.cff`.
