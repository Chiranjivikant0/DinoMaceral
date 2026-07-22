"""Training/eval engine: AMP, cosine schedule with warmup, checkpoint/resume,
CSV logging, tiled full-image inference."""
import csv
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import IGNORE_INDEX
from data import MaceralDataset, compute_class_weights, worker_init_fn
from losses import CombinedLoss
from metrics import SegMeter


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cosine_lr(step, total, base_lr, warmup):
    if step < warmup:
        return base_lr * (step + 1) / warmup
    t = (step - warmup) / max(total - warmup, 1)
    return base_lr * 0.5 * (1 + math.cos(math.pi * t))


@torch.no_grad()
def tiled_logits(model, img, num_classes, tile=512, stride=384, amp=True):
    """img: 1,3,H,W normalized. Averages softmax over overlapping tiles."""
    dev = next(model.parameters()).device
    _, _, H, W = img.shape
    ph = max(tile - H, 0)
    pw = max(tile - W, 0)
    if ph or pw:
        img = F.pad(img, (0, pw, 0, ph), mode="reflect")
    _, _, Hp, Wp = img.shape
    prob = torch.zeros(1, num_classes, Hp, Wp, device=dev)
    cnt = torch.zeros(1, 1, Hp, Wp, device=dev)
    ys = list(range(0, max(Hp - tile, 0) + 1, stride))
    xs = list(range(0, max(Wp - tile, 0) + 1, stride))
    if ys[-1] != Hp - tile:
        ys.append(Hp - tile)
    if xs[-1] != Wp - tile:
        xs.append(Wp - tile)
    for y in ys:
        for x in xs:
            patch = img[:, :, y:y + tile, x:x + tile].to(dev, non_blocking=True)
            with torch.autocast("cuda", enabled=amp and dev.type == "cuda"):
                out = model(patch)
            prob[:, :, y:y + tile, x:x + tile] += out.softmax(1).float()
            cnt[:, :, y:y + tile, x:x + tile] += 1
    prob = prob / cnt.clamp(min=1)
    return prob[:, :, :H, :W]


@torch.no_grad()
def evaluate(model, dataset, cfg, num_classes=3, save_preds_dir=None):
    model.eval()
    meter = SegMeter(boundary_tol=cfg.boundary_tol)
    per_image = []
    for i in range(len(dataset)):
        item = dataset[i]
        img = item["image"].unsqueeze(0)
        target = item["mask"]
        prob = tiled_logits(model, img, num_classes, cfg.tile, cfg.tile_stride, cfg.amp)
        pred = prob.argmax(1)[0].cpu()
        m = SegMeter(boundary_tol=cfg.boundary_tol)
        m.update(pred, target)
        r = m.results()
        per_image.append({"id": item["id"], "mIoU": r["mIoU"], "PA": r["overall_PA"]})
        meter.update(pred, target)
        if save_preds_dir:
            from PIL import Image as PILImage
            os.makedirs(save_preds_dir, exist_ok=True)
            PILImage.fromarray(pred.numpy().astype("uint8")).save(
                os.path.join(save_preds_dir, f"IMG_{item['id']:04d}_pred.png"))
    return meter.results(), per_image


def train(cfg):
    set_seed(cfg.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(cfg.out, exist_ok=True)

    train_ds = MaceralDataset(cfg.root, "train", cfg)
    val_ds = MaceralDataset(cfg.root, "val", cfg)
    loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True,
                        num_workers=cfg.num_workers, pin_memory=True,
                        worker_init_fn=worker_init_fn, persistent_workers=cfg.num_workers > 0)

    from models.factory import build_model, param_count
    model = build_model(cfg.model, cfg.pretrained).to(dev)
    print(f"model={cfg.model} params={param_count(model)/1e6:.2f}M device={dev}")

    cw = compute_class_weights(cfg.root, train_ds.ids, cfg.class_weight_power) \
        if cfg.use_class_weights else None
    print("class weights:", None if cw is None else [round(float(x), 3) for x in cw])
    criterion = CombinedLoss(cw, cfg.w_ce, cfg.w_focal, cfg.w_dice, cfg.focal_gamma).to(dev)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and dev.type == "cuda")
    steps_per_epoch = len(loader)
    total_steps = steps_per_epoch * cfg.epochs
    warmup = int(total_steps * cfg.warmup_frac)

    start_epoch, best_miou, gstep = 0, -1.0, 0
    ckpt_last = os.path.join(cfg.out, "last.pt")
    if cfg.resume and os.path.exists(cfg.resume):
        ck = torch.load(cfg.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best_miou, gstep = ck["epoch"] + 1, ck["best_miou"], ck["gstep"]
        print(f"resumed from {cfg.resume} at epoch {start_epoch}")

    log_path = os.path.join(cfg.out, "log.csv")
    if not os.path.exists(log_path):
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "loss", "lr", "val_mIoU", "val_PA",
                                    "IoU_V", "IoU_I", "IoU_L", "time_min"])

    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        t0 = time.time()
        run_loss = 0.0
        for batch in loader:
            lr = cosine_lr(gstep, total_steps, cfg.lr, warmup)
            for g in opt.param_groups:
                g["lr"] = lr
            img = batch["image"].to(dev, non_blocking=True)
            tgt = batch["mask"].to(dev, non_blocking=True)
            with torch.autocast("cuda", enabled=cfg.amp and dev.type == "cuda"):
                logits = model(img)
                loss, _ = criterion(logits, tgt)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if cfg.grad_clip:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            run_loss += loss.item()
            gstep += 1
        run_loss /= max(steps_per_epoch, 1)

        val_res = {}
        if (epoch + 1) % cfg.val_every == 0 or epoch == cfg.epochs - 1:
            val_res, _ = evaluate(model, val_ds, cfg)
            if val_res["mIoU"] > best_miou:
                best_miou = val_res["mIoU"]
                torch.save({"model": model.state_dict(), "cfg": vars(cfg),
                            "epoch": epoch, "val": val_res},
                           os.path.join(cfg.out, "best.pt"))
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch,
                    "best_miou": best_miou, "gstep": gstep, "cfg": vars(cfg)}, ckpt_last)

        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([
                epoch, f"{run_loss:.4f}", f"{lr:.2e}",
                f"{val_res.get('mIoU', float('nan')):.4f}", f"{val_res.get('overall_PA', float('nan')):.4f}",
                f"{val_res.get('IoU_vitrinite', float('nan')):.4f}",
                f"{val_res.get('IoU_inertinite', float('nan')):.4f}",
                f"{val_res.get('IoU_liptinite', float('nan')):.4f}",
                f"{(time.time() - t0) / 60:.1f}"])
        msg = f"epoch {epoch + 1}/{cfg.epochs} loss {run_loss:.4f}"
        if val_res:
            msg += f" | val mIoU {val_res['mIoU']:.4f} (best {best_miou:.4f})"
        print(msg, flush=True)

    with open(os.path.join(cfg.out, "done.json"), "w") as f:
        json.dump({"best_val_mIoU": best_miou, "epochs": cfg.epochs}, f)
    return best_miou
