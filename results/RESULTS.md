# Full results

Test-set, mean ± std over seeds, released protocol (`prepared/splits.csv`). Ignore label (46% of pixels) excluded.

| Model | n | mIoU | PA | IoU V | IoU I | IoU L | BF1 |
|---|---|---|---|---|---|---|---|
| U-Net | 3 | 74.0 ± 1.4 | 85.2 ± 1.0 | 77.3 ± 1.8 | 67.0 ± 0.8 | 77.7 ± 1.9 | 65.8 ± 0.9 |
| DeepLabV3+ | 3 | 76.8 ± 0.6 | 86.7 ± 0.6 | 79.0 ± 0.9 | 70.1 ± 2.0 | 81.2 ± 1.5 | 71.9 ± 0.4 |
| U-maceralnet (re-impl.) | 3 | 80.0 ± 1.3 | 88.7 ± 0.9 | 82.2 ± 1.4 | 72.8 ± 2.0 | 84.9 ± 2.5 | 72.6 ± 1.1 |
| SegFormer-B2 | 5 | 84.2 ± 1.4 | 91.3 ± 1.0 | 86.3 ± 1.5 | 77.8 ± 1.9 | 88.4 ± 1.1 | 81.2 ± 1.5 |
| MaceralDINO — frozen | 3 | 83.0 ± 0.7 | 90.6 ± 0.4 | 85.3 ± 0.5 | 75.6 ± 1.2 | 88.2 ± 0.3 | 80.2 ± 0.4 |
| MaceralDINO — LoRA | 5 | 85.5 ± 1.0 | 92.1 ± 0.6 | 87.4 ± 1.0 | 79.4 ± 1.7 | 89.6 ± 0.8 | 82.8 ± 0.7 |
| MaceralDINO — LoRA + semi | 5 | 85.8 ± 0.7 | 92.3 ± 0.4 | 87.9 ± 0.6 | 80.0 ± 1.6 | 89.4 ± 0.6 | 82.7 ± 0.1 |
| MaceralDINO — full FT | 5 | 88.5 ± 1.1 | 94.0 ± 0.7 | 90.3 ± 1.1 | 84.4 ± 1.8 | 90.6 ± 0.7 | 84.5 ± 0.8 |

## Difficulty stratification (full-FT)

| Subset | n | mIoU | IoU V | IoU I | IoU L |
|---|---|---|---|---|---|
| All | 64 | 88.3 | 90.4 | 84.9 | 89.6 |
| Single-dominant | 52 | 93.3 | 94.7 | 88.9 | 96.2 |
| Mixed fields | 12 | 78.5 | 74.2 | 77.2 | 83.9 |

## Significance (paired per-image Wilcoxon)

- full-FT vs U-maceralnet: p = 8e-8 ; vs SegFormer-B2: p = 2.5e-4 (mixed subset p = 0.016)

## Per-seed mIoU

- **U-Net**: s0=75.60, s1=73.37, s2=73.00
- **DeepLabV3+**: s0=77.39, s1=76.72, s2=76.23
- **U-maceralnet (re-impl.)**: s0=78.98, s1=79.60, s2=81.39
- **SegFormer-B2**: s0=83.46, s1=82.45, s2=84.91, s3=84.10, s4=85.99
- **MaceralDINO — frozen**: s0=82.33, s1=83.64, s2=83.15
- **MaceralDINO — LoRA**: s0=85.56, s1=84.54, s2=84.33, s3=86.32, s4=86.61
- **MaceralDINO — LoRA + semi**: s0=85.16, s1=86.39, s2=85.19, s3=85.51, s4=86.60
- **MaceralDINO — full FT**: s0=87.93, s1=87.35, s2=88.31, s3=90.20, s4=88.46
