"""Side-by-side qualitative comparison across ALL models
(original | ground truth | each model's prediction), Xu-et-al. Fig-5 style.
Predictions are shown only in the annotated (non-ignore) region; ignore is grey.

Two modes:

1) BROWSE every test image (default) -- one sheet per image so you can flip
   through them and choose the best-looking ones:

     python compare_models.py --root "$ROOT" --out /kaggle/working/compare \
       --ckpts "U-maceralnet=runs/u_maceralnet_s0/best.pt,U-Net=runs/unet_s0/best.pt,DeepLabV3+=runs/deeplabv3p_s0/best.pt,SegFormer-B2=runs/segformer_b2_s0/best.pt,MaceralDINO-LoRA=runs/dinov2_sup_s0/best.pt,MaceralDINO-FT=runs/dinov2_full_s0/best.pt"

   -> writes  <out>/per_image/IMG_0179.png ... and a contact_sheet_*.png
   (thumbnail index) so you can pick IDs quickly. Each model column also
   prints that model's per-image mIoU.

2) FINAL figure for the paper from the IDs you picked:

     python compare_models.py --root "$ROOT" --out /kaggle/working/compare \
       --ids 179,292,20 --ckpts "...same as above..."

   -> writes  <out>/fig_compare_models.pdf/.png  (multi-row, publication-ready)

Column order follows the --ckpts order.
"""
import argparse
import csv
import os

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from config import CLASSES, IGNORE_INDEX, NUM_CLASSES, Config
from data import MaceralDataset
from engine import tiled_logits
from models.factory import build_model

Image.MAX_IMAGE_PIXELS = None
CLASS_RGB = np.array([[220, 40, 40], [235, 220, 40], [60, 80, 235]], np.uint8)  # V,I,L
IGNORE_RGB = np.array([60, 60, 60], np.uint8)


def load(path, root):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = Config()
    for k, v in ck.get("cfg", {}).items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    cfg.root = root
    net = build_model(cfg.model, pretrained=False)
    net.load_state_dict(ck["model"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return net.to(dev).eval(), cfg


@torch.no_grad()
def predict(net, cfg, item):
    prob = tiled_logits(net, item["image"].unsqueeze(0), NUM_CLASSES,
                        cfg.tile, cfg.tile_stride, cfg.amp)[0]
    return prob.argmax(0).cpu().numpy()


def per_image_miou(pred, tgt):
    valid = tgt != IGNORE_INDEX
    if valid.sum() == 0:
        return float("nan")
    p, t = pred[valid], tgt[valid]
    ious = []
    for c in range(NUM_CLASSES):
        pc, tc = p == c, t == c
        if tc.sum() == 0 and pc.sum() == 0:
            continue
        u = (pc | tc).sum()
        ious.append((pc & tc).sum() / u if u > 0 else 0.0)
    return float(np.mean(ious)) if ious else float("nan")


def color_valid(pred, tgt):
    out = np.full((*pred.shape, 3), IGNORE_RGB, np.uint8)
    valid = tgt != IGNORE_INDEX
    for c in range(NUM_CLASSES):
        out[(pred == c) & valid] = CLASS_RGB[c]
    return out


def color_gt(tgt):
    out = np.full((*tgt.shape, 3), IGNORE_RGB, np.uint8)
    for c in range(NUM_CLASSES):
        out[tgt == c] = CLASS_RGB[c]
    return out


def denorm(item):
    img = item["image"].numpy().transpose(1, 2, 0)
    return (img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])).clip(0, 1)


def legend(fig):
    from matplotlib.patches import Patch
    h = [Patch(facecolor=np.array(CLASS_RGB[i]) / 255, edgecolor="k", label=CLASSES[i].capitalize())
         for i in range(NUM_CLASSES)]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))


def render_row(iid, item, models, out_dir, meta):
    """One sheet for a single image (browse mode)."""
    tgt = item["mask"].numpy()
    img = denorm(item)
    ncol = 2 + len(models)
    fig, ax = plt.subplots(1, ncol, figsize=(2.4 * ncol, 2.7))
    ax[0].imshow(img); ax[0].set_title("(a) Original", fontsize=9)
    ax[1].imshow(color_gt(tgt)); ax[1].set_title("(b) Ground truth", fontsize=9)
    for k, (n, net, cfg) in enumerate(models):
        pr = predict(net, cfg, item)
        ax[2 + k].imshow(color_valid(pr, tgt))
        ax[2 + k].set_title(f"{n}\nmIoU {per_image_miou(pr, tgt) * 100:.1f}", fontsize=8)
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle(f"IMG_{iid:04d}  ({meta.get(iid, '')})", fontsize=9, y=1.02)
    legend(fig)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(os.path.join(out_dir, f"IMG_{iid:04d}.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)


def render_grid(ids, ds, models, out, meta):
    """Multi-row publication figure for the chosen ids."""
    ncol = 2 + len(models)
    fig, axes = plt.subplots(len(ids), ncol, figsize=(2.3 * ncol, 2.3 * len(ids)))
    if len(ids) == 1:
        axes = axes[None, :]
    titles = ["(a) Original", "(b) Ground truth"] + \
             [f"({chr(99 + i)}) {n}" for i, (n, _, _) in enumerate(models)]
    for r, iid in enumerate(ids):
        item = ds[ds.ids.index(iid)]
        tgt = item["mask"].numpy()
        axes[r, 0].imshow(denorm(item))
        axes[r, 1].imshow(color_gt(tgt))
        for k, (n, net, cfg) in enumerate(models):
            axes[r, 2 + k].imshow(color_valid(predict(net, cfg, item), tgt))
        for c in range(ncol):
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(titles[c], fontsize=9)
    legend(fig)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(os.path.join(out, "fig_compare_models.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out, "fig_compare_models.png"), dpi=160, bbox_inches="tight")
    print("saved", os.path.join(out, "fig_compare_models.pdf"))


def contact_sheet(out_dir, per_dir, ids, cols=4):
    """Assemble a thumbnail index of all per-image sheets for quick picking."""
    thumbs = []
    for iid in ids:
        p = os.path.join(per_dir, f"IMG_{iid:04d}.png")
        if os.path.exists(p):
            thumbs.append(Image.open(p))
    if not thumbs:
        return
    w = min(t.width for t in thumbs)
    thumbs = [t.resize((w, int(t.height * w / t.width))) for t in thumbs]
    rows = (len(thumbs) + cols - 1) // cols
    rh = max(t.height for t in thumbs)
    sheet = Image.new("RGB", (w * cols, rh * rows), "white")
    for i, t in enumerate(thumbs):
        sheet.paste(t, ((i % cols) * w, (i // cols) * rh))
    for k in range(0, len(thumbs), cols * 6):  # split into pages of 24
        page = sheet.crop((0, (k // cols) * rh, w * cols, min(((k // cols) + 6) * rh, rh * rows)))
        page.save(os.path.join(out_dir, f"contact_sheet_{k // (cols*6) + 1}.png"))
    print("contact sheet(s) written to", out_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="compare")
    ap.add_argument("--ckpts", required=True, help='"name=path,name=path,..."')
    ap.add_argument("--ids", default="", help="comma-separated ids -> final grid; empty -> browse all")
    ap.add_argument("--split", default="test")
    a = ap.parse_args()

    specs = [p.split("=", 1) for p in a.ckpts.split(",")]
    models = [(n, *load(p, a.root)) for n, p in specs]
    print("models:", [n for n, _, _ in models])
    ds = MaceralDataset(a.root, a.split, models[0][2], train=False)
    meta = {int(r["id"]): r["illumination"]
            for r in csv.DictReader(open(os.path.join(a.root, "prepared", "metadata.csv")))}

    if a.ids:                                            # final paper figure
        os.makedirs(a.out, exist_ok=True)
        ids = [int(x) for x in a.ids.split(",")]
        print("assembling final grid for ids:", ids)
        render_grid(ids, ds, models, a.out, meta)
    else:                                                # browse every image
        per_dir = os.path.join(a.out, "per_image")
        os.makedirs(per_dir, exist_ok=True)
        print(f"rendering all {len(ds.ids)} {a.split} images to {per_dir} ...")
        for j, iid in enumerate(ds.ids):
            render_row(iid, ds[j], models, per_dir, meta)
            if (j + 1) % 10 == 0:
                print(f"  {j + 1}/{len(ds.ids)}")
        contact_sheet(a.out, per_dir, ds.ids)
        print("\nBrowse per_image/*.png (or the contact sheets), then rerun with"
              " --ids a,b,c to build the final figure.")


if __name__ == "__main__":
    main()
