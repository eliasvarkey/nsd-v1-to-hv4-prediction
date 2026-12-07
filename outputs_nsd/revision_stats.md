# Revision statistics (V1 -> V2/V3/hV4, kernel ridge vs ridge)

Bootstrap over test images (B=1000); exact sign-flip test across 8 subjects; noise ceiling from NSD ncsnr assuming 3 repeats per image.

| Target | Mean gain (r) | Subjects > 0 | Subjects with CI > 0 | Sign-flip p | Headroom share (residual) | Ceiling r | Ridge % of ceiling | Vertices with ridge r > ceiling |
|---|---|---|---|---|---|---|---|---|
| V1→V2 | +0.0008 | 8/8 | 8/8 | 0.0078 | 0.43% | 0.631 | 162.8% | 97% |
| V1→V3 | +0.0014 | 8/8 | 8/8 | 0.0078 | 0.49% | 0.610 | 151.2% | 86% |
| V1→hV4 | +0.0032 | 8/8 | 7/8 | 0.0078 | 0.70% | 0.598 | 120.5% | 62% |

## Trends

- **hierarchy_gain**: mean slope +0.00120, sign-flip p = 0.0078, monotonic in 7/8 subjects
- **hierarchy_headroom_share**: mean slope +0.00137, sign-flip p = 0.0781, monotonic in 4/8 subjects
- **scaling_gain**: mean slope +0.00068, sign-flip p = 0.0078
- mean gain by training fraction: 10%: +0.0009, 25%: +0.0016, 50%: +0.0023, 100%: +0.0032

## Grid-edge hits

- subj03: scaling 0.1 rep1
- subj08: scaling 0.1 rep1
