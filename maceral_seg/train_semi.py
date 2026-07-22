"""Phase-2 training: DINOv2+LoRA segmenter with mean-teacher semi-supervision.

Supervised: CombinedLoss on labeled crops (as train.py).
Unsupervised: EMA-teacher pseudo-labels on weak views; confidence-masked,
class-weighted CE on student's strong views; weight ramps up over warmup.

  python train_semi.py --root <root> --out /kaggle/working/runs/dinov2_semi_s0 --seed 0
  python train_semi.py --root <root> --sup_only 1 ...    # ablation: no unlabeled
"""
import argparse
import copy
import csv
import json
import os
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import IGNORE_INDEX, Config
from data import MaceralDataset, compute_class_weights, worker_init_fn
from engine import cosine_lr, evaluate, set_seed
from losses import CombinedLoss
from semi_data import UnlabeledDataset


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="runs/dinov2_semi_s0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch_size", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lora_r", type=int, default=8,
                    help="0 = frozen backbone (decoder-only ablation)")
    ap.add_argument("--full_ft", type=int, default=0,
                    help="1 = unfreeze the whole backbone (full fine-tune "
                         "ablation; backbone LR is scaled by 0.05, use "
                         "--batch_size 4 on 16GB GPUs)")
    ap.add_argument("--conf_thresh", default="0.95,0.98,0.92",
                    help="per-class pseudo-label confidence thresholds V,I,L "
                         "(single value broadcasts); strict inertinite fights "
                         "V<->I confirmation bias")
    ap.add_argument("--classmix", type=int, default=1,
                    help="ClassMix mixing of unlabeled strong views")
    ap.add_argument("--unsup_weight", type=float, default=1.0)
    ap.add_argument("--ema_decay", type=float, default=0.996)
    ap.add_argument("--ema_start_epochs", type=int, default=3,
                    help="teacher = exact student copy for this many epochs, then EMA")
    ap.add_argument("--sup_only", type=int, default=0)
    ap.add_argument("--resume", default="")
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--smoke", type=int, default=0)
    return ap.parse_args()


@torch.no_grad()
def ema_update(teacher, student, decay):
    for tp, sp in zip(teacher.parameters(), student.parameters()):
        tp.mul_(decay).add_(sp, alpha=1 - decay)
    for tb, sb in zip(teacher.buffers(), student.buffers()):
        if tb.dtype.is_floating_point:                    # EMA BN stats too, so
            tb.mul_(decay).add_(sb, alpha=1 - decay)      # stats match lagged weights
        else:
            tb.copy_(sb)


def main():
    a = parse()
    cfg = Config()
    cfg.root, cfg.seed, cfg.out = a.root, a.seed, a.out
    cfg.model = "dinov2_full" if a.full_ft else \
        ("dinov2_lora" if a.lora_r > 0 else "dinov2_frozen")
    cfg.lora_r = 0 if a.full_ft else a.lora_r          # saved in checkpoints
    cfg.crop = 518                       # multiple of 14
    cfg.tile = 518
    cfg.tile_stride = 392                # 28-aligned
    cfg.epochs, cfg.batch_size, cfg.lr = a.epochs, a.batch_size, a.lr
    cfg.weight_decay = 1e-4
    if a.smoke:
        cfg.epochs, cfg.batch_size, a.num_workers = 2, 2, 0
    taus = [float(x) for x in str(a.conf_thresh).split(",")]
    if len(taus) == 1:
        taus = taus * 3
    assert len(taus) == 3, "--conf_thresh needs 1 or 3 values"
    print(vars(cfg) | {"conf": taus, "classmix": a.classmix, "sup_only": a.sup_only})

    set_seed(cfg.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(cfg.out, exist_ok=True)

    train_ds = MaceralDataset(cfg.root, "train", cfg)
    val_ds = MaceralDataset(cfg.root, "val", cfg)
    sup_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True,
                            num_workers=a.num_workers, pin_memory=True,
                            worker_init_fn=worker_init_fn,
                            persistent_workers=a.num_workers > 0)
    if not a.sup_only:
        un_ds = UnlabeledDataset(cfg.root, crop=cfg.crop)
        un_loader = DataLoader(un_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True,
                               num_workers=a.num_workers, pin_memory=True,
                               worker_init_fn=worker_init_fn,
                               persistent_workers=a.num_workers > 0)
        un_iter = iter(un_loader)

    from models.dinov2_seg import DinoV2Seg
    student = DinoV2Seg(lora_r=cfg.lora_r).to(dev)
    if a.full_ft:
        for p_ in student.backbone.parameters():
            p_.requires_grad = True
    teacher = copy.deepcopy(student).to(dev)
    for p in teacher.parameters():
        p.requires_grad = False
    n_train = sum(p.numel() for p in student.parameters() if p.requires_grad)
    print(f"mode={cfg.model} trainable params: {n_train/1e6:.2f}M")

    cw = compute_class_weights(cfg.root, train_ds.ids, cfg.class_weight_power)
    print("class weights:", [round(float(x), 3) for x in cw])
    criterion = CombinedLoss(cw, cfg.w_ce, cfg.w_focal, cfg.w_dice, cfg.focal_gamma).to(dev)
    cw_dev = cw.to(dev)

    if a.full_ft:
        bb = set(id(p) for p in student.backbone.parameters())
        g_bb = [p for p in student.parameters() if p.requires_grad and id(p) in bb]
        g_dec = [p for p in student.parameters() if p.requires_grad and id(p) not in bb]
        opt = torch.optim.AdamW(
            [{"params": g_bb, "lr_scale": 0.05}, {"params": g_dec, "lr_scale": 1.0}],
            lr=cfg.lr, weight_decay=cfg.weight_decay)
        params = g_bb + g_dec
    else:
        params = [p for p in student.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and dev.type == "cuda")
    steps_per_epoch = len(sup_loader)
    total_steps = steps_per_epoch * cfg.epochs
    warmup = int(total_steps * cfg.warmup_frac)

    start_epoch, best_miou, gstep = 0, -1.0, 0
    if a.resume and os.path.exists(a.resume):
        ck = torch.load(a.resume, map_location="cpu", weights_only=False)
        student.load_state_dict(ck["student"])
        teacher.load_state_dict(ck["teacher"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best_miou, gstep = ck["epoch"] + 1, ck["best_miou"], ck["gstep"]
        print(f"resumed at epoch {start_epoch}")

    log_path = os.path.join(cfg.out, "log.csv")
    if not os.path.exists(log_path):
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "loss_sup", "loss_unsup", "mask_frac",
                                    "val_mIoU", "IoU_V", "IoU_I", "IoU_L", "time_min"])

    for epoch in range(start_epoch, cfg.epochs):
        student.train()
        teacher.eval()
        t0 = time.time()
        run_sup, run_un, run_mask = 0.0, 0.0, 0.0
        for batch in sup_loader:
            lr = cosine_lr(gstep, total_steps, cfg.lr, warmup)
            for g in opt.param_groups:
                g["lr"] = lr * g.get("lr_scale", 1.0)
            img = batch["image"].to(dev, non_blocking=True)
            tgt = batch["mask"].to(dev, non_blocking=True)
            with torch.autocast("cuda", enabled=cfg.amp and dev.type == "cuda"):
                loss_sup, _ = criterion(student(img), tgt)
            loss = loss_sup
            loss_un = torch.tensor(0.0, device=dev)
            mask_frac = 0.0
            if not a.sup_only:
                try:
                    ub = next(un_iter)
                except StopIteration:
                    un_iter = iter(un_loader)
                    ub = next(un_iter)
                weak = ub["weak"].to(dev, non_blocking=True)
                strong = ub["strong"].to(dev, non_blocking=True)
                # UniMatch-style: pseudo-labels from the CURRENT student on the
                # weak view (eval mode to keep BN stats clean); the EMA teacher
                # is only the smoothed model used for validation/final eval.
                student.eval()
                with torch.no_grad(), torch.autocast("cuda", enabled=cfg.amp and dev.type == "cuda"):
                    t_prob = student(weak).softmax(1)
                student.train()
                conf, pseudo = t_prob.max(1)
                tau = torch.tensor(taus, device=dev)[pseudo]      # per-class threshold
                keep = conf >= tau
                pseudo = torch.where(keep, pseudo, torch.full_like(pseudo, IGNORE_INDEX))
                mask_frac = keep.float().mean().item()
                if a.classmix:
                    # paste half the classes of a rolled partner into each view;
                    # breaks co-adapted errors, standard cure for confirmation bias
                    B = strong.shape[0]
                    src_img, src_lbl = strong.clone(), pseudo.clone()
                    perm = torch.roll(torch.arange(B, device=dev), 1)
                    for b in range(B):
                        s = perm[b].item()
                        cls = src_lbl[s].unique()
                        cls = cls[cls != IGNORE_INDEX]
                        if len(cls) == 0:
                            continue
                        pick = cls[torch.randperm(len(cls), device=dev)[:max(1, len(cls) // 2)]]
                        m = torch.isin(src_lbl[s], pick)
                        strong[b] = torch.where(m.unsqueeze(0), src_img[s], strong[b])
                        pseudo[b] = torch.where(m, src_lbl[s], pseudo[b])
                ramp = min(1.0, gstep / max(warmup, 1)) * a.unsup_weight
                with torch.autocast("cuda", enabled=cfg.amp and dev.type == "cuda"):
                    s_logits = student(strong)
                    loss_un = F.cross_entropy(s_logits, pseudo, weight=cw_dev,
                                              ignore_index=IGNORE_INDEX)
                    if torch.isnan(loss_un):
                        loss_un = torch.tensor(0.0, device=dev)
                    loss = loss_sup + ramp * loss_un
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            # warm start: teacher == student until it can produce useful
            # pseudo-labels; afterwards smooth EMA tracking
            decay = 0.0 if epoch < a.ema_start_epochs else a.ema_decay
            ema_update(teacher, student, decay)
            run_sup += loss_sup.item()
            run_un += float(loss_un.detach())
            run_mask += mask_frac
            gstep += 1
        n = max(steps_per_epoch, 1)
        run_sup, run_un, run_mask = run_sup / n, run_un / n, run_mask / n

        val_res = {}
        if (epoch + 1) % cfg.val_every == 0 or epoch == cfg.epochs - 1:
            val_res, _ = evaluate(teacher, val_ds, cfg)      # teacher = eval model
            if val_res["mIoU"] > best_miou:
                best_miou = val_res["mIoU"]
                torch.save({"model": teacher.state_dict(), "cfg": vars(cfg),
                            "epoch": epoch, "val": val_res},
                           os.path.join(cfg.out, "best.pt"))
        torch.save({"student": student.state_dict(), "teacher": teacher.state_dict(),
                    "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch, "best_miou": best_miou, "gstep": gstep,
                    "cfg": vars(cfg)}, os.path.join(cfg.out, "last.pt"))
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, f"{run_sup:.4f}", f"{run_un:.4f}", f"{run_mask:.3f}",
                                    f"{val_res.get('mIoU', float('nan')):.4f}",
                                    f"{val_res.get('IoU_vitrinite', float('nan')):.4f}",
                                    f"{val_res.get('IoU_inertinite', float('nan')):.4f}",
                                    f"{val_res.get('IoU_liptinite', float('nan')):.4f}",
                                    f"{(time.time() - t0) / 60:.1f}"])
        msg = f"epoch {epoch + 1}/{cfg.epochs} sup {run_sup:.4f} unsup {run_un:.4f} mask {run_mask:.2f}"
        if val_res:
            msg += f" | val mIoU {val_res['mIoU']:.4f} (best {best_miou:.4f})"
        print(msg, flush=True)

    with open(os.path.join(cfg.out, "done.json"), "w") as f:
        json.dump({"best_val_mIoU": best_miou}, f)


if __name__ == "__main__":
    main()
