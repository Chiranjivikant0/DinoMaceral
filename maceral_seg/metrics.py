"""Streaming metrics: confusion-matrix scores, boundary F1, maceral-% MAE.

All metrics exclude ignore-index pixels. Matches definitions used by the
U-maceralnet baseline (PA, IoU, precision, recall) plus mIoU/Dice/BF1/MAE.
"""
import torch
import torch.nn.functional as F

from config import CLASSES, IGNORE_INDEX, NUM_CLASSES


class SegMeter:
    def __init__(self, boundary_tol=2):
        self.cm = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.float64)
        self.btol = boundary_tol
        self.bf1_stats = torch.zeros(NUM_CLASSES, 4, dtype=torch.float64)  # tp_p, n_p, tp_r, n_r
        self.mae_sum = torch.zeros(NUM_CLASSES, dtype=torch.float64)
        self.n_images = 0

    @torch.no_grad()
    def update(self, pred, target):
        """pred/target: H,W int tensors (single image)."""
        valid = target != IGNORE_INDEX
        p, t = pred[valid], target[valid]
        idx = t * NUM_CLASSES + p
        cm = torch.bincount(idx, minlength=NUM_CLASSES**2).reshape(NUM_CLASSES, NUM_CLASSES)
        self.cm += cm.double().cpu()
        self._update_boundary(pred, target)
        # maceral percentage MAE over valid region
        if valid.sum() > 0:
            for c in range(NUM_CLASSES):
                fp = (p == c).double().mean()
                ft = (t == c).double().mean()
                self.mae_sum[c] += (fp - ft).abs().cpu()
        self.n_images += 1

    @torch.no_grad()
    def _update_boundary(self, pred, target):
        """Per-class boundary F1 with pixel tolerance (BF score)."""
        valid = (target != IGNORE_INDEX)
        for c in range(NUM_CLASSES):
            pm = ((pred == c) & valid).float()[None, None]
            tm = ((target == c) & valid).float()[None, None]
            if tm.sum() == 0 and pm.sum() == 0:
                continue
            pb = self._boundary(pm)
            tb = self._boundary(tm)
            if pb.sum() == 0 and tb.sum() == 0:
                continue
            k = 2 * self.btol + 1
            tb_d = F.max_pool2d(tb, k, stride=1, padding=self.btol)
            pb_d = F.max_pool2d(pb, k, stride=1, padding=self.btol)
            self.bf1_stats[c, 0] += (pb * tb_d).sum().cpu()   # pred boundary hits
            self.bf1_stats[c, 1] += pb.sum().cpu()
            self.bf1_stats[c, 2] += (tb * pb_d).sum().cpu()   # target boundary hits
            self.bf1_stats[c, 3] += tb.sum().cpu()

    @staticmethod
    def _boundary(m):
        er = -F.max_pool2d(-m, 3, stride=1, padding=1)        # erosion
        return (m - er).clamp(0, 1)

    def results(self):
        cm = self.cm
        tp = cm.diag()
        fp = cm.sum(0) - tp
        fn = cm.sum(1) - tp
        iou = tp / (tp + fp + fn).clamp(min=1)
        prec = tp / (tp + fp).clamp(min=1)
        rec = tp / (tp + fn).clamp(min=1)
        dice = 2 * tp / (2 * tp + fp + fn).clamp(min=1)
        pa_c = rec                                            # per-class PA == recall (baseline convention)
        bp = self.bf1_stats[:, 0] / self.bf1_stats[:, 1].clamp(min=1)
        br = self.bf1_stats[:, 2] / self.bf1_stats[:, 3].clamp(min=1)
        bf1 = 2 * bp * br / (bp + br).clamp(min=1e-9)
        out = {
            "overall_PA": (tp.sum() / cm.sum().clamp(min=1)).item(),
            "mIoU": iou.mean().item(),
            "mDice": dice.mean().item(),
            "mBF1": bf1.mean().item(),
            "mean_PA": pa_c.mean().item(),
            "mean_precision": prec.mean().item(),
            "mean_recall": rec.mean().item(),
        }
        for i, name in enumerate(CLASSES):
            out[f"IoU_{name}"] = iou[i].item()
            out[f"Dice_{name}"] = dice[i].item()
            out[f"PA_{name}"] = pa_c[i].item()
            out[f"precision_{name}"] = prec[i].item()
            out[f"recall_{name}"] = rec[i].item()
            out[f"BF1_{name}"] = bf1[i].item()
            out[f"MAE_pct_{name}"] = (self.mae_sum[i] / max(self.n_images, 1)).item() * 100
        return out
