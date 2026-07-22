"""Train a model.

Examples (Kaggle):
  python train.py --model unet --seed 0 --root /kaggle/input/coal-image-dataset-1 --out /kaggle/working/runs/unet_s0
  python train.py --model segformer_b2 --seed 0 --root <root> --out runs/segformer_s0
  python train.py --model unet --smoke 1 --root <root> --out /tmp/smoke   # 2-min sanity run
"""
import argparse

from config import MODEL_DEFAULTS, Config
from engine import train


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="unet",
                    choices=["unet", "u_maceralnet", "deeplabv3p", "segformer_b2"])
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=0)
    ap.add_argument("--lr", type=float, default=0.0)
    ap.add_argument("--resume", default="")
    ap.add_argument("--no_pretrained", action="store_true")
    ap.add_argument("--no_class_weights", action="store_true")
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--smoke", type=int, default=0, help="1 = tiny 2-epoch sanity run")
    return ap.parse_args()


def main():
    a = parse()
    cfg = Config()
    for k, v in MODEL_DEFAULTS[a.model].items():
        setattr(cfg, k, v)
    cfg.model, cfg.root, cfg.seed = a.model, a.root, a.seed
    cfg.resume = a.resume
    cfg.num_workers = a.num_workers
    cfg.pretrained = not a.no_pretrained
    cfg.use_class_weights = not a.no_class_weights
    if a.epochs:
        cfg.epochs = a.epochs
    if a.batch_size:
        cfg.batch_size = a.batch_size
    if a.lr:
        cfg.lr = a.lr
    cfg.out = a.out or f"runs/{a.model}_s{a.seed}"
    if a.smoke:
        cfg.epochs, cfg.batch_size, cfg.val_every, cfg.num_workers = 2, 2, 1, 0
    print(vars(cfg))
    train(cfg)


if __name__ == "__main__":
    main()
