"""Evaluate a checkpoint on val or test split; writes metrics JSON + per-image CSV.

  python eval.py --ckpt runs/unet_s0/best.pt --root <root> --split test --save_preds 0
"""
import argparse
import csv
import json
import os

import torch

from config import Config
from data import MaceralDataset
from engine import evaluate
from models.factory import build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--root", default=".")
    ap.add_argument("--split", default="test", choices=["val", "test", "train"])
    ap.add_argument("--save_preds", type=int, default=0)
    a = ap.parse_args()

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    saved = ck.get("cfg", {})
    cfg = Config()
    for k, v in saved.items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    cfg.root = a.root

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg.model, pretrained=False).to(dev)
    model.load_state_dict(ck["model"])

    ds = MaceralDataset(a.root, a.split, cfg, train=False)
    out_dir = os.path.dirname(a.ckpt)
    preds_dir = os.path.join(out_dir, f"preds_{a.split}") if a.save_preds else None
    res, per_image = evaluate(model, ds, cfg, save_preds_dir=preds_dir)

    tag = f"{a.split}_metrics"
    with open(os.path.join(out_dir, f"{tag}.json"), "w") as f:
        json.dump(res, f, indent=2)
    with open(os.path.join(out_dir, f"{tag}_per_image.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "mIoU", "PA"])
        w.writeheader()
        w.writerows(per_image)

    print(json.dumps(res, indent=2))
    print(f"\nsaved to {out_dir}/{tag}.json")


if __name__ == "__main__":
    main()
