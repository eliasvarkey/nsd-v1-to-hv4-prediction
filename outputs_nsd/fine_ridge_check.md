# Audit: kernel ridge vs FINELY tuned ridge

Ridge refit with 281 alphas (0.025-decade steps), selected by 5-fold CV inside training images.

| Comparison | Target | Gain vs coarse ridge | Gain vs fine ridge | Subjects > 0 (fine) | Sign-flip p (fine) |
|---|---|---|---|---|---|
| main | V1→V2 | +0.0008 | +0.0006 | 8/8 | 0.0078 |
| main | V1→V3 | +0.0014 | +0.0014 | 8/8 | 0.0078 |
| main | V1→hV4 | +0.0032 | +0.0030 | 8/8 | 0.0078 |
| gsr | V1→V2 | | +0.0009 | 8/8 | 0.0078 |
| gsr | V1→V3 | | +0.0017 | 8/8 | 0.0078 |
| gsr | V1→hV4 | | +0.0030 | 8/8 | 0.0078 |
| image | V1→V2 | | +0.0005 | 8/8 | 0.0078 |
| image | V1→V3 | | +0.0011 | 8/8 | 0.0078 |
| image | V1→hV4 | | +0.0020 | 8/8 | 0.0078 |

## Trends (fine ridge)

- **hierarchy_main**: mean slope +0.00121, sign-flip p = 0.0078, monotonic 8/8
- **hierarchy_gsr**: mean slope +0.00103, sign-flip p = 0.0078, monotonic 7/8
- **hierarchy_image**: mean slope +0.00073, sign-flip p = 0.0078, monotonic 7/8
- **scaling**: mean slope +0.00079, sign-flip p = 0.0078
- scaling mean gain: 10%: +0.0004, 25%: +0.0014, 50%: +0.0022, 100%: +0.0030

## vim-1 (fine ridge)

- S1: V1→V2 -0.0009 [-0.0010,-0.0008], V1→V3 -0.0011 [-0.0012,-0.0010], V1→V4 +0.0002 [+0.0002,+0.0003]
- S2: V1→V2 -0.0006 [-0.0006,-0.0005], V1→V3 -0.0022 [-0.0023,-0.0021], V1→V4 +0.0021 [+0.0020,+0.0023]

## Fine-grid edge hits

- none
