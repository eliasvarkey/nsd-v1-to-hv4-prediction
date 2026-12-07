# Grid-resolution simulation (true map exactly linear)

5 synthetic datasets: 3000 images, 400 inputs, 150 targets, linear ground truth of rank 20.

| Seed | Ridge r (fine) | Kernel - coarse ridge | Kernel - fine ridge |
|---|---|---|---|
| 100 | 0.658 | +0.0004 | -0.0001 |
| 101 | 0.655 | +0.0001 | +0.0000 |
| 102 | 0.656 | +0.0003 | -0.0000 |
| 103 | 0.661 | +0.0002 | +0.0000 |
| 104 | 0.660 | -0.0001 | -0.0001 |

- Mean gain vs coarse ridge: +0.0002 ± 0.0001 (4/5 > 0)
- Mean gain vs fine ridge: -0.0000 ± 0.0000 (2/5 > 0)
