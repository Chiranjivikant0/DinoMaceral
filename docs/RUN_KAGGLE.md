# Running the benchmark on Kaggle

## 0. Setup (once per notebook)

Notebook settings: **Accelerator = GPU (T4 x2 or P100)**, Internet = ON.
Add your dataset (`coal-image-dataset-1`) via "+ Add Input". Upload the `maceral_seg/`
folder as a second Kaggle dataset OR paste it into the notebook working dir.

```python
# Cell 1 — locate dataset root (the folder that CONTAINS prepared/)
import os, glob
hits = glob.glob("/kaggle/input/**/prepared/splits.csv", recursive=True)
assert hits, "prepared/ not found under /kaggle/input — check dataset upload"
ROOT = os.path.dirname(os.path.dirname(hits[0]))
print("ROOT =", ROOT)
```

```python
# Cell 2 — locate the code wherever it was uploaded, copy it out of the
# read-only input dir, and cd into it. IMPORTANT: the scripts import each other
# (config.py, data.py, ...), so they MUST run from inside maceral_seg/ via
# !python — never paste module files into notebook cells.
import glob, os, shutil
code_hits = glob.glob("/kaggle/input/**/maceral_seg/train.py", recursive=True)
assert code_hits, "maceral_seg/ not found under /kaggle/input"
shutil.copytree(os.path.dirname(code_hits[0]), "/kaggle/working/maceral_seg",
                dirs_exist_ok=True)
%cd /kaggle/working/maceral_seg
!pip -q install segmentation-models-pytorch   # only needed for deeplabv3p
```

## 1. Smoke test first (~2 min) — always do this before long runs

```python
!python train.py --model unet --smoke 1 --root "$ROOT" --out /kaggle/working/smoke
```
Expect: prints model params, class weights (liptinite weight several times larger
than vitrinite/inertinite), 2 epochs, a val mIoU line. If this passes, the
pipeline is sound.

## 2a. Multi-seed queue (RECOMMENDED — replaces manual runs)

One command per session runs the whole experiment queue inside a time budget,
skipping finished runs, resuming interrupted ones, and evaluating each on test:

```python
!python run_seeds.py --root "{ROOT}" --budget_h 8      # T4? add --eta_scale 1.5
```

Session ritual:
1. Add the PREVIOUS session's notebook output as an Input (Add Input -> Your
   Work) so finished results and checkpoints carry over. Seed-0 results ship
   inside the code dataset (maceral_seg/runs/) and are imported automatically.
2. Run the command above. Set `--budget_h` ~1h below your real session limit.
3. When it prints the aggregate table: **Save Version**.

Repeat sessions until the table shows n=5 seeds for dinov2_sup and
segformer_b2, n>=3 for the rest. Then we move to analysis.

## 2b. Manual baseline runs (fallback)

One seed of each model first; then remaining seeds (0..4) as GPU quota allows.

```python
for model in ["unet", "u_maceralnet", "deeplabv3p", "segformer_b2"]:
    !python train.py --model {model} --seed 0 --root "$ROOT" \
        --out /kaggle/working/runs/{model}_s0
```

Approx single-run times (P100, 512-crops): unet ~2.5 h, u_maceralnet ~4 h,
deeplabv3p ~2 h, segformer_b2 ~2 h. Use `--epochs 40` for a quick first pass
if quota is tight — relative ordering is usually stable.

**Resume after interruption** (Kaggle 9-h session limit):
```python
!python train.py --model unet --seed 0 --root "$ROOT" \
    --out /kaggle/working/runs/unet_s0 --resume /kaggle/working/runs/unet_s0/last.pt
```

## 3. Test-set evaluation (only after model choices are frozen)

```python
!python eval.py --ckpt /kaggle/working/runs/unet_s0/best.pt --root "$ROOT" --split test
```
Writes `test_metrics.json` (all metrics incl. per-class IoU, boundary F1,
maceral-% MAE) + per-image CSV next to the checkpoint.

## 4. Persist results

`/kaggle/working` is wiped between sessions unless you save:
Notebook → "Save Version" keeps outputs; or download `runs/` zips; or push
metrics JSONs to a private GitHub repo. Checkpoints `best.pt`/`last.pt` are
what you need to keep.

## Phase 2 — DINOv2 + LoRA + semi-supervised (train_semi.py)

```python
# smoke test first (~3 min, downloads DINOv2 weights once)
!python train_semi.py --smoke 1 --root "{ROOT}" --out /kaggle/working/smoke2
# full run (~4-5 h on P100)
!python train_semi.py --seed 0 --root "{ROOT}" --out /kaggle/working/runs/dinov2_semi_s0
# supervised-only ablation (needed for the paper)
!python train_semi.py --seed 0 --sup_only 1 --root "{ROOT}" --out /kaggle/working/runs/dinov2_sup_s0
# evaluate (same eval.py; checkpoint stores the EMA-teacher weights)
!python eval.py --ckpt /kaggle/working/runs/dinov2_semi_s0/best.pt --root "{ROOT}" --split test
```

Key knobs: `--conf_thresh 0.95` (pseudo-label confidence), `--unsup_weight 1.0`,
`--lora_r 8`. Watch the `mask` column in the log — the fraction of unlabeled
pixels passing the confidence gate; healthy range 0.5-0.9 by mid-training.

## Honest analysis pass (analyze.py) — run against the FLAGSHIP checkpoint

```python
!pip -q install scipy
!python analyze.py \
    --ckpt   /kaggle/working/runs/dinov2_full_s2/best.pt \
    --ckpt_b /kaggle/working/runs/segformer_b2_s3/best.pt \
    --root "{ROOT}" --out /kaggle/working/analysis_full
```
Verify freshness first: `!grep -c "by_difficulty" analyze.py` must be >=1.
Confirm the two printed lines read `OURS ... dinov2_full` and
`BASELINE ... segformer_b2`. Outputs: pooled metrics split by difficulty
(single-class vs mixed fields) and illumination, honest per-image mIoU +
paired Wilcoxon (all and mixed-only), conformal coverage, a GT-noise
candidate list, and valid-region-masked figures. Download the whole
`analysis_full/` folder.

## Numbers to beat (U-maceralnet paper, their internal 561-img split)

avg PA 84.0 / IoU 75.2 · V IoU 81.6 · I IoU 73.5 · **L IoU 70.7**
Our protocol differs (public 319 imgs, leakage-safe splits) — the paper
comparison row comes from OUR U-maceralnet reimplementation runs.

## Notes

- Val selection = best mIoU on val (31 imgs); test is touched once at the end.
- All runs log to `<out>/log.csv`; plot loss/val curves from there.
- Class weights are computed from train masks and cached; delete
  `prepared/class_weights.json` if you change the split.
- 5-seed protocol: repeat with `--seed 1..4`, aggregate mean ± std.
