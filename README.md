# MaceralDINO — a reproducible benchmark for coal maceral group segmentation

Code, data splits, and evaluation protocol for adapting the **DINOv2** vision
foundation model to **coal maceral group segmentation** (vitrinite / inertinite
/ liptinite) on the public Mendeley dataset
[`10.17632/mnh5hhg7r2.1`](https://doi.org/10.17632/mnh5hhg7r2.1).

Repository: <https://github.com/Chiranjivikant0/DinoMaceral>

> Prior maceral-segmentation papers report single runs on private data with
> random splits that leak near-duplicate fields. We release a duplicate-audited,
> difficulty-stratified, multi-seed benchmark so results are comparable.

## Headline results (test set, mean ± std over seeds)

| Model | Trainable params | mIoU (%) | Pixel Acc. (%) | seeds |
|---|---|---|---|---|
| U-Net (scratch) | ~31 M | 74.0 ± 1.4 | 85.2 | 3 |
| DeepLabV3+ (R101) | ~59 M | 76.8 ± 0.6 | 86.7 | 3 |
| U-maceralnet (re-impl.) | ~8 M | 80.0 ± 1.3 | 88.7 | 3 |
| SegFormer-B2 | ~27 M | 84.2 ± 1.4 | 91.3 | 5 |
| **MaceralDINO — frozen** | **1.5 M** | 83.0 ± 0.7 | 90.6 | 3 |
| **MaceralDINO — LoRA** | **2.7 M** | 85.5 ± 1.0 | 92.1 | 5 |
| **MaceralDINO — full FT** | ~89 M | **88.5 ± 1.1** | **94.0** | 5 |

Full tables in [`results/RESULTS.md`](results/RESULTS.md).

## Setup

```bash
git clone https://github.com/Chiranjivikant0/DinoMaceral.git
cd DinoMaceral
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10, PyTorch 2.x, one 16 GB GPU. DINOv2 weights download on first run.

## Data

Download "A coal maceral dataset with corresponding labels" from Mendeley
(<https://doi.org/10.17632/mnh5hhg7r2.1>, CC BY 4.0), arrange as
`<root>/data_aug/IMG_####_org.png` + `<root>/label_aug/IMG_####_lbl.png`, then:

```bash
python maceral_seg/scripts/01_prepare_dataset.py --root <root>
```
Masks: `0=vitrinite, 1=inertinite, 2=liptinite, 255=ignore`.

## Reproduce

```bash
python maceral_seg/train.py --model segformer_b2 --seed 0 --root <root> --out runs/segformer_b2_s0
python maceral_seg/train_semi.py --seed 0 --sup_only 1 --root <root> --out runs/dinov2_lora_s0        # LoRA
python maceral_seg/train_semi.py --seed 0 --sup_only 1 --lora_r 0 --root <root> --out runs/dinov2_frozen_s0
python maceral_seg/train_semi.py --seed 0 --sup_only 1 --full_ft 1 --batch_size 4 --root <root> --out runs/dinov2_full_s0
python maceral_seg/eval.py    --ckpt runs/dinov2_full_s0/best.pt --root <root> --split test
python maceral_seg/analyze.py --ckpt runs/dinov2_full_s0/best.pt --ckpt_b runs/segformer_b2_s0/best.pt --root <root> --out analysis
python maceral_seg/run_seeds.py --root <root> --budget_h 8      # full multi-seed grid
```
See [`docs/RUN_KAGGLE.md`](docs/RUN_KAGGLE.md) for the Kaggle workflow.

## Evaluation protocol

Splits: `prepared/splits.csv` (224/31/64, group-aware, seed 42). Never split a
`dup_group` across sets. Ignore label 255 excluded from all metrics. Report
mean ± std over ≥3 seeds, paired Wilcoxon, and the single-class vs mixed-field
stratification (`analyze.py` does this automatically).

## License & citation

Code: MIT ([`LICENSE`](LICENSE)). Split/metadata files derive from the CC BY 4.0
dataset. Raw images belong to their original authors and are not redistributed.
Please cite both this work and the dataset — see [`CITATION.cff`](CITATION.cff).
