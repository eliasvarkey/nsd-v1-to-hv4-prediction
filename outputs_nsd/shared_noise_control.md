# Shared-noise control: global signal regression (GSR)

8 subjects. Ridge vs RBF kernel ridge after removing the global signal from V1 and each target.

| Target | Ridge r raw → GSR | Gain raw | Gain GSR | Subjects > 0 | Subjects with CI > 0 | Sign-flip p | Headroom share (GSR) |
|---|---|---|---|---|---|---|---|
| V1→V2 | 0.822 → 0.780 | +0.0008 | +0.0009 | 8/8 | 8/8 | 0.0078 | 0.38% |
| V1→V3 | 0.754 → 0.702 | +0.0014 | +0.0018 | 8/8 | 8/8 | 0.0078 | 0.51% |
| V1→hV4 | 0.657 → 0.598 | +0.0032 | +0.0032 | 8/8 | 8/8 | 0.0078 | 0.62% |

## Hierarchy trends after GSR

- **hierarchy_gain**: mean slope +0.00114, sign-flip p = 0.0078, monotonic in 7/8 subjects
- **hierarchy_headroom_share**: mean slope +0.00120, sign-flip p = 0.0547, monotonic in 3/8 subjects

## Grid-edge hits

- none
