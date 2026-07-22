# Dataset QC Report — Coal Maceral Dataset (Mendeley 10.17632/mnh5hhg7r2.1)

Prepared automatically on 2026-07-17 by `scripts/01_prepare_dataset.py`.

## Contents of `prepared/`

| File | Description |
|---|---|
| `images/IMG_####.png` | 319 originals, cropped to the annotated field (captions/frames removed) |
| `masks/IMG_####.png` | single-channel masks: **0=vitrinite, 1=inertinite, 2=liptinite, 255=ignore** |
| `metadata.csv` | per-image size, illumination, class fractions, duplicate group |
| `dup_groups.csv` | near-duplicate groups (dhash, Hamming ≤ 6) |
| `splits.csv` | train/val/test = 224/31/64, **group-aware + stratified** |
| `unlabeled.csv` | 378 unlabeled originals with sample prefix + illumination tag |

## Key statistics

- Pairs verified: **319/319**, no missing files. 4 labels were stored rotated 90° vs their originals (IDs 135, 156, 266, 271) — auto-corrected by content correlation, alignment visually verified.
- Class balance (pixel fractions after cropping): **vitrinite 35.7%, inertinite 16.2%, liptinite 5.5%, ignore 42.6%**. Liptinite present (>0.5% of pixels) in only **102/319 images** → severe class imbalance, justifies liptinite-focused methods.
- Illumination: **280 white-light + 39 fluorescence** (labeled); **354 + 24** (unlabeled). Mixed-modality must be stratified/reported.
- Near-duplicates: **319 images → 313 unique field groups** (2 exact duplicates, 12 near-duplicate pairs). Random splits would leak these across train/test — `splits.csv` keeps groups together. **Always split at group level.**
- Ignore (black) pixels = region boundaries + cracks + minerals + unannotated areas + occasional caption remnants. Treat as ignore-index in the loss, never as a semantic class.

## Known label-noise artifacts (document in the paper)

1. Some originals contain burned-in text (scale bars, maceral names like "Resinite", arrows) that annotators sometimes painted over (e.g., ID 135 caption area labeled vitrinite).
2. Images were enhanced/upscaled with "MejorarImagen" per the dataset description — possible resampling artifacts.
3. A few images stored upside-down relative to captions (content-label alignment unaffected).
4. Anti-aliased region boundaries → ~5% off-palette pixels, assigned to nearest class or ignore (>60 RGB distance).

## Split protocol (leakage-safe)

70/10/20 at duplicate-group level, stratified jointly by (has-fluorescence, has-liptinite), seed 42.
Result: train 224 / val 31 / test 64 images.

## Baseline numbers to beat (U-maceralnet, IJCPU 2026, on the authors' 561-image internal version)

Avg: PA 84.0, IoU 75.2, Precision 87.5, Recall 89.7.
Per class IoU: vitrinite 81.6, inertinite 73.5, liptinite 70.7.
Note: not split-identical to this public 319-image release — reimplement U-maceralnet under this protocol for a fair comparison.
