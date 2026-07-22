"""Dataset and augmentation for the prepared coal maceral dataset.

Expects:
  <root>/prepared/images/IMG_####.png
  <root>/prepared/masks/IMG_####.png   (0=vitrinite 1=inertinite 2=liptinite 255=ignore)
  <root>/prepared/splits.csv           (id,split)
Train: random scale + 512 crop + flips/rot90 + photometric jitter.
Val/Test: full image (tiled inference handled in engine.py).
"""
import csv
import json
import os
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from config import IGNORE_INDEX, MEAN, NUM_CLASSES, STD

Image.MAX_IMAGE_PIXELS = None


def read_split_ids(root, split):
    path = os.path.join(root, "prepared", "splits.csv")
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return sorted(int(r["id"]) for r in rows if r["split"] == split)


def compute_class_weights(root, ids, power=0.5, cache="class_weights.json"):
    """Inverse-frequency^power weights from train masks, cached next to splits."""
    cache_path = os.path.join(root, "prepared", cache)
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            saved = json.load(f)
        if saved.get("ids_hash") == hash(tuple(ids)) % 10**9 and saved.get("power") == power:
            return torch.tensor(saved["weights"], dtype=torch.float32)
    counts = np.zeros(NUM_CLASSES, dtype=np.float64)
    for i in ids:
        m = np.asarray(Image.open(os.path.join(root, "prepared", "masks", f"IMG_{i:04d}.png")))
        for c in range(NUM_CLASSES):
            counts[c] += (m == c).sum()
    freq = counts / counts.sum()
    w = (1.0 / np.maximum(freq, 1e-8)) ** power
    w = w / w.mean()
    try:
        with open(cache_path, "w") as f:
            json.dump({"weights": w.tolist(), "counts": counts.tolist(),
                       "ids_hash": hash(tuple(ids)) % 10**9, "power": power}, f)
    except OSError:
        pass  # read-only input dir (e.g., /kaggle/input) — fine, just skip cache
    return torch.tensor(w, dtype=torch.float32)


def normalize(img_t):
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    return (img_t - mean) / std


class MaceralDataset(Dataset):
    def __init__(self, root, split, cfg=None, train=None):
        self.root = root
        self.split = split
        self.train = (split == "train") if train is None else train
        self.cfg = cfg
        self.ids = read_split_ids(root, split)
        if not self.ids:
            raise RuntimeError(f"No ids for split={split} under {root}")

    def __len__(self):
        return len(self.ids)

    def _load(self, i):
        img = Image.open(os.path.join(self.root, "prepared", "images", f"IMG_{i:04d}.png")).convert("RGB")
        msk = Image.open(os.path.join(self.root, "prepared", "masks", f"IMG_{i:04d}.png"))
        return img, msk

    def __getitem__(self, idx):
        i = self.ids[idx]
        img, msk = self._load(i)
        if self.train:
            img_t, msk_t = self._train_transform(img, msk)
        else:
            img_t = torch.from_numpy(np.asarray(img, np.float32).transpose(2, 0, 1)) / 255.0
            img_t = normalize(img_t)
            msk_t = torch.from_numpy(np.asarray(msk, np.int64))
        return {"image": img_t, "mask": msk_t, "id": i}

    # ---------------- train-time augmentation ----------------
    def _train_transform(self, img, msk):
        cfg = self.cfg
        crop = cfg.crop
        # random scale
        s = random.uniform(cfg.scale_min, cfg.scale_max)
        w, h = img.size
        nw, nh = max(int(w * s), crop), max(int(h * s), crop)
        if (nw, nh) != (w, h):
            img = img.resize((nw, nh), Image.BILINEAR)
            msk = msk.resize((nw, nh), Image.NEAREST)
        # random crop (bias towards crops containing rare classes half the time)
        a_img, a_msk = np.asarray(img), np.asarray(msk)
        for attempt in range(8):
            x = random.randint(0, a_img.shape[1] - crop)
            y = random.randint(0, a_img.shape[0] - crop)
            mc = a_msk[y:y + crop, x:x + crop]
            if attempt >= 4 or (mc != IGNORE_INDEX).mean() > 0.25:
                break
        ic = a_img[y:y + crop, x:x + crop]
        # flips / rot90
        if random.random() < 0.5:
            ic, mc = ic[:, ::-1], mc[:, ::-1]
        if random.random() < 0.5:
            ic, mc = ic[::-1], mc[::-1]
        k = random.randint(0, 3)
        if k:
            ic, mc = np.rot90(ic, k), np.rot90(mc, k)
        ic = np.ascontiguousarray(ic)
        mc = np.ascontiguousarray(mc)
        img_t = torch.from_numpy(ic.transpose(2, 0, 1).astype(np.float32)) / 255.0
        # photometric jitter (brightness/contrast/saturation)
        if random.random() < 0.8:
            img_t = img_t * random.uniform(0.8, 1.25)                       # brightness
            m = img_t.mean(dim=(1, 2), keepdim=True)
            img_t = (img_t - m) * random.uniform(0.8, 1.25) + m             # contrast
            g = img_t.mean(dim=0, keepdim=True)
            img_t = torch.lerp(g.expand_as(img_t), img_t, random.uniform(0.7, 1.3))  # saturation
            img_t = img_t.clamp(0, 1)
        img_t = normalize(img_t)
        return img_t, torch.from_numpy(mc.astype(np.int64))


def worker_init_fn(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed + worker_id)
    random.seed(seed + worker_id)
