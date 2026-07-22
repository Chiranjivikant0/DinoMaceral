"""Paper-analysis pass for a trained checkpoint (honest reporting edition).

Key properties:
  * Per-image mIoU is a STANDARD Jaccard averaged over classes present in the
    ground truth OR predicted for that image, so hallucinating an absent class
    lowers the score (no single-class inflation).
  * The test set is stratified by difficulty (single-dominant-class vs.
    genuinely mixed fields) and metrics are reported per stratum, because
    ~80% of images are single-maceral grains and the pooled number alone
    over-states real difficulty.
  * Qualitative figures mask predictions to the annotated (non-ignore) region,
    so the picture reflects what is actually evaluated; a faint outline marks
    the ignore region for transparency.
  * A ground-truth-disagreement flag lists images where BOTH models agree with
    each other but disagree with the label (likely annotation noise).

Produces, under --out:
  overall_metrics.json     pooled confusion-matrix metrics on valid pixels
  by_difficulty.csv        pooled metrics on single-class vs mixed subsets
  by_illumination.csv      pooled metrics white vs fluorescence
  per_image.csv            honest per-image mIoU/PA + illumination + dominance
  paired_test.json         per-image paired Wilcoxon vs a second checkpoint
  conformal.json           split-conformal coverage (valid pixels)
  gt_disagreement.csv      images where both models agree but differ from GT
  figures/IMG_*.png        image | GT | ours(valid) | baseline(valid) | errors

Usage:
  python analyze.py --ckpt runs/dinov2_full_s2/best.pt --root "$ROOT" \
      --ckpt_b runs/segformer_b2_s3/best.pt --out /kaggle/working/analysis_full
"""
import argparse
import csv
import json
import os

import numpy as np
import torch

from config import CLASSES, IGNORE_INDEX, NUM_CLASSES, Config
from data import MaceralDataset
from engine import tiled_logits
from metrics import SegMeter
from models.factory import build_model

CLASS_RGB = np.array([[220, 40, 40], [235, 220, 40], [60, 80, 235]], np.uint8)  # V,I,L
IGNORE_RGB = np.array([60, 60, 60], np.uint8)


def load_ckpt(path, root):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = Config()
    for k, v in ck.get("cfg", {}).items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    cfg.root = root
    model = build_model(cfg.model, pretrained=False)
    model.load_state_dict(ck["model"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return model.to(dev).eval(), cfg


def read_meta(root):
    meta = {}
    with open(os.path.join(root, "prepared", "metadata.csv")) as f:
        for r in csv.DictReader(f):
            meta[int(r["id"])] = r
    return meta


@torch.no_grad()
def predict_probs(model, cfg, item):
    img = item["image"].unsqueeze(0)
    return tiled_logits(model, img, NUM_CLASSES, cfg.tile, cfg.tile_stride, cfg.amp)[0].cpu()


def per_image_miou(pred, tgt):
    """Standard per-image mean IoU over classes appearing in GT or prediction
    (within valid pixels). False positives for absent classes count as IoU 0,
    so this cannot be gamed by single-class dominance."""
    valid = tgt != IGNORE_INDEX
    if valid.sum() == 0:
        return float("nan"), float("nan"), {}
    p, t = pred[valid], tgt[valid]
    ious = {}
    for c in range(NUM_CLASSES):
        pc, tc = p == c, t == c
        if tc.sum() == 0 and pc.sum() == 0:
            continue                                  # class truly irrelevant here
        union = (pc | tc).sum().float()
        ious[c] = ((pc & tc).sum().float() / union).item() if union > 0 else 0.0
    miou = sum(ious.values()) / len(ious) if ious else float("nan")
    pa = (p == t).float().mean().item()
    return miou, pa, ious


def dominant_share(tgt):
    valid = tgt[tgt != IGNORE_INDEX]
    if valid.numel() == 0:
        return 1.0
    return max((valid == c).float().mean().item() for c in range(NUM_CLASSES))


def colorize_valid(pred, tgt):
    """Colour the prediction only where GT is annotated; ignore region -> grey."""
    out = np.full((*pred.shape, 3), IGNORE_RGB, np.uint8)
    valid = tgt != IGNORE_INDEX
    for c in range(NUM_CLASSES):
        out[(pred == c) & valid] = CLASS_RGB[c]
    return out


def colorize_gt(tgt):
    out = np.full((*tgt.shape, 3), IGNORE_RGB, np.uint8)
    for c in range(NUM_CLASSES):
        out[tgt == c] = CLASS_RGB[c]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ckpt_b", default="")
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="analysis")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--mixed_thresh", type=float, default=0.90,
                    help="an image is 'mixed' if its dominant class occupies "
                         "less than this share of valid pixels")
    ap.add_argument("--n_figs", type=int, default=9)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "figures"), exist_ok=True)

    model, cfg = load_ckpt(a.ckpt, a.root)
    print(f"[analyze] OURS     = {a.ckpt}  (model: {cfg.model})")
    model_b = cfg_b = None
    if a.ckpt_b:
        model_b, cfg_b = load_ckpt(a.ckpt_b, a.root)
        print(f"[analyze] BASELINE = {a.ckpt_b}  (model: {cfg_b.model})")

    meta = read_meta(a.root)
    test_ds = MaceralDataset(a.root, "test", cfg, train=False)
    val_ds = MaceralDataset(a.root, "val", cfg, train=False)

    # ---- conformal calibration on val (LAC score = 1 - p_true) ----
    scores = []
    for i in range(len(val_ds)):
        item = val_ds[i]
        prob = predict_probs(model, cfg, item)
        tgt = item["mask"]
        valid = tgt != IGNORE_INDEX
        p_true = prob.permute(1, 2, 0)[valid].gather(1, tgt[valid].unsqueeze(1)).squeeze(1)
        scores.append((1 - p_true)[::4])
    s = torch.cat(scores)
    n = s.numel()
    qhat = float(torch.quantile(s.float(), min(1.0, (n + 1) * (1 - a.alpha) / n)))

    # ---- test pass ----
    pooled = {"all": SegMeter(), "single": SegMeter(), "mixed": SegMeter(),
              "white": SegMeter(), "fluor": SegMeter()}
    per_img, rows_b_miou, rows_b_pa = [], {}, {}
    cov_n = cov_hit = 0
    cls_cov = torch.zeros(NUM_CLASSES, 2)
    preds_cache, gts_cache, ids_order = {}, {}, []

    for i in range(len(test_ds)):
        item = test_ds[i]
        iid = item["id"]
        prob = predict_probs(model, cfg, item)
        pred = prob.argmax(0)
        tgt = item["mask"]
        miou_i, pa_i, _ = per_image_miou(pred, tgt)
        share = dominant_share(tgt)
        diff = "single" if share >= a.mixed_thresh else "mixed"
        illum = meta[iid]["illumination"]
        pooled["all"].update(pred, tgt)
        pooled[diff].update(pred, tgt)
        pooled[illum].update(pred, tgt)
        row = {"id": iid, "illumination": illum, "difficulty": diff,
               "dominant_share": round(share, 3), "mIoU": miou_i, "PA": pa_i}
        # conformal
        valid = tgt != IGNORE_INDEX
        pv = prob.permute(1, 2, 0)[valid]
        sets = pv >= (1 - qhat)
        sets.scatter_(1, pv.argmax(1, keepdim=True), True)
        tv = tgt[valid]
        hits = sets.gather(1, tv.unsqueeze(1)).squeeze(1)
        cov_hit += int(hits.sum()); cov_n += int(valid.sum())
        for c in range(NUM_CLASSES):
            mc = tv == c
            cls_cov[c, 0] += int(hits[mc].sum()); cls_cov[c, 1] += int(mc.sum())
        if model_b is not None:
            pb = predict_probs(model_b, cfg_b, item).argmax(0)
            mb, pab, _ = per_image_miou(pb, tgt)
            rows_b_miou[iid], rows_b_pa[iid] = mb, pab
            preds_cache[iid] = (pred, pb)
        else:
            preds_cache[iid] = (pred, None)
        gts_cache[iid] = tgt
        row["mIoU_baseline"] = rows_b_miou.get(iid, "")
        per_img.append(row); ids_order.append(iid)

    # ---- write per-image + pooled tables ----
    with open(os.path.join(a.out, "per_image.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_img[0].keys()))
        w.writeheader(); w.writerows(per_img)

    def dump_pooled(path, keys, label):
        with open(os.path.join(a.out, path), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([label, "n_images", "mIoU", "overall_PA"] + [f"IoU_{c}" for c in CLASSES])
            for k in keys:
                r = pooled[k].results()
                n_img = sum(1 for x in per_img if (x["difficulty"] == k or x["illumination"] == k or k == "all"))
                w.writerow([k, n_img, f"{r['mIoU']:.4f}", f"{r['overall_PA']:.4f}"]
                           + [f"{r[f'IoU_{c}']:.4f}" for c in CLASSES])

    dump_pooled("by_difficulty.csv", ["all", "single", "mixed"], "subset")
    dump_pooled("by_illumination.csv", ["all", "white", "fluor"], "subset")
    with open(os.path.join(a.out, "overall_metrics.json"), "w") as f:
        json.dump(pooled["all"].results(), f, indent=2)

    conf = {"alpha": a.alpha, "qhat": qhat,
            "coverage": cov_hit / max(cov_n, 1),
            "class_conditional_coverage": {
                CLASSES[c]: (cls_cov[c, 0] / cls_cov[c, 1].clamp(min=1)).item()
                for c in range(NUM_CLASSES)}}
    with open(os.path.join(a.out, "conformal.json"), "w") as f:
        json.dump(conf, f, indent=2)

    # ---- paired significance (honest per-image mIoU) ----
    if rows_b_miou:
        from scipy.stats import wilcoxon
        for tag, xa, ya in [("mIoU", [r["mIoU"] for r in per_img],
                             [rows_b_miou[r["id"]] for r in per_img])]:
            pass
        x = [r["mIoU"] for r in per_img]
        y = [rows_b_miou[r["id"]] for r in per_img]
        try:
            _, p = wilcoxon(x, y)
        except ValueError:
            p = float("nan")
        # also on the mixed subset only (the meaningful comparison)
        xm = [r["mIoU"] for r in per_img if r["difficulty"] == "mixed"]
        ym = [rows_b_miou[r["id"]] for r in per_img if r["difficulty"] == "mixed"]
        try:
            _, pm = wilcoxon(xm, ym) if len(xm) >= 6 else (None, float("nan"))
        except ValueError:
            pm = float("nan")
        with open(os.path.join(a.out, "paired_test.json"), "w") as f:
            json.dump({"model_ours": cfg.model, "model_baseline": cfg_b.model,
                       "n_all": len(x), "per_image_mIoU_ours": float(np.mean(x)),
                       "per_image_mIoU_baseline": float(np.mean(y)),
                       "wins_ours": int(sum(1 for a_, b_ in zip(x, y) if a_ > b_)),
                       "wilcoxon_p_all": float(p),
                       "n_mixed": len(xm),
                       "mixed_mIoU_ours": float(np.mean(xm)) if xm else None,
                       "mixed_mIoU_baseline": float(np.mean(ym)) if ym else None,
                       "wilcoxon_p_mixed": float(pm)}, f, indent=2)

    # ---- GT-disagreement flag: both models agree with each other, differ from GT ----
    if model_b is not None:
        rows = []
        for iid in ids_order:
            pred, pb = preds_cache[iid]
            tgt = gts_cache[iid]
            valid = tgt != IGNORE_INDEX
            agree = ((pred == pb) & valid).float().sum() / valid.sum().clamp(min=1)
            correct = ((pred == tgt) & valid).float().sum() / valid.sum().clamp(min=1)
            if agree > 0.85 and correct < 0.6:      # models concur, both "wrong"
                rows.append({"id": iid, "models_agree": round(float(agree), 3),
                             "agree_with_GT": round(float(correct), 3),
                             "note": "likely GT/label-noise candidate"})
        with open(os.path.join(a.out, "gt_disagreement.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["id", "models_agree", "agree_with_GT", "note"])
            w.writeheader(); w.writerows(rows)
        print(f"[analyze] GT-noise candidates: {len(rows)} images")

    # ---- qualitative figures: worst / median / best by honest per-image mIoU,
    #      predictions MASKED to the annotated region ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = sorted(range(len(per_img)), key=lambda k: per_img[k]["mIoU"])
    k = max(a.n_figs // 3, 1)
    mid = len(order) // 2
    picks = order[:k] + order[mid - k // 2: mid - k // 2 + k] + order[-k:]
    for idx in picks:
        iid = per_img[idx]["id"]
        di = test_ds.ids.index(iid)
        item = test_ds[di]
        pred, pb = preds_cache[iid]
        tgt = gts_cache[iid].numpy()
        img = item["image"].numpy().transpose(1, 2, 0)
        img = (img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])).clip(0, 1)
        ncol = 4 + (model_b is not None)
        fig, ax = plt.subplots(1, ncol, figsize=(4 * ncol, 4))
        ax[0].imshow(img); ax[0].set_title(f"IMG_{iid:04d} ({per_img[idx]['difficulty']})")
        ax[1].imshow(colorize_gt(tgt)); ax[1].set_title("ground truth")
        ax[2].imshow(colorize_valid(pred.numpy(), tgt))
        ax[2].set_title(f"ours (mIoU {per_img[idx]['mIoU']*100:.1f})")
        c = 3
        if model_b is not None:
            ax[c].imshow(colorize_valid(pb.numpy(), tgt))
            ax[c].set_title(f"baseline ({rows_b_miou[iid]*100:.1f})"); c += 1
        err = ((pred.numpy() != tgt) & (tgt != IGNORE_INDEX))
        ax[c].imshow(img); ax[c].imshow(err, cmap="Reds", alpha=0.55)
        ax[c].set_title("ours errors (valid only)")
        for x_ in ax: x_.axis("off")
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "figures", f"IMG_{iid:04d}.png"), dpi=110)
        plt.close(fig)

    r = pooled["all"].results()
    rs = pooled["single"].results(); rm = pooled["mixed"].results()
    print(json.dumps({
        "pooled_all_mIoU": round(r["mIoU"], 4),
        "single_class_subset_mIoU": round(rs["mIoU"], 4),
        "mixed_subset_mIoU": round(rm["mIoU"], 4),
        "n_single": sum(1 for x in per_img if x["difficulty"] == "single"),
        "n_mixed": sum(1 for x in per_img if x["difficulty"] == "mixed"),
        "conformal_coverage": round(conf["coverage"], 4)}, indent=2))
    print(f"outputs in {a.out}/")


if __name__ == "__main__":
    main()
