# Headroom share against the finely tuned ridge

Share of ridge's unexplained variance recovered by kernel ridge, sum(r_krr^2 - r_ridge^2) / sum(1 - r_ridge^2).

| Target | Mean share, fine ridge | Mean share, coarse ridge (as in 04_stats.py) |
|---|---|---|
| V1→V2 | 0.32% | 0.43% |
| V1→V3 | 0.49% | 0.49% |
| V1→hV4 | 0.66% | 0.70% |

## Trend across V2, V3, hV4

- **share_fine**: mean slope +0.00171, positive in 7/8 subjects, monotonic in 6/8, sign-flip p = 0.0156
- **share_coarse**: mean slope +0.00137, positive in 5/8 subjects, monotonic in 4/8, sign-flip p = 0.0781

Check: largest difference from the coarse share saved by 04_stats.py = 0.00e+00; largest difference of the refit fine-ridge mean r from the one saved by 08_fine_ridge_check.py = 1.11e-16
