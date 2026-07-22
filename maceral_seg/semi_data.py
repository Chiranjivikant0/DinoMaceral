"""Unlabeled dataset for semi-supervised training.

Serves weak/strong augmented crop pairs from the 378 unlabeled images listed in
prepared/unlabeled.csv (files live in <root>/data_aug/).
"""
import csv
import os
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from data import normalize

Image.MAX_IMAGE_PIXELS = None


class UnlabeledDataset(Dataset):
    def __init__(self, root, crop=518, scale_min=0.75, scale_max=1.5):
        self.root = root
        self.crop, self.smin, self.smax = crop, scale_min, scale_max
        path = os.path.join(root, "prepared", "unlabeled.csv")
        with open(path) as f:
            self.files = [r["file"] for r in csv.DictReader(f)]
        if not self.files:
            raise RuntimeError("unlabeled.csv empty")

    def __len__(self):
        return len(self.files)

    def _crop(self, img):
        crop = self.crop
        s = random.uniform(self.smin, self.smax)
        w, h = img.size
        nw, nh = max(int(w * s), crop), max(int(h * s), crop)
        if (nw, nh) != (w, h):
            img = img.resize((nw, nh), Image.BILINEAR)
        a = np.asarray(img)
        x = random.randint(0, a.shape[1] - crop)
        y = random.randint(0, a.shape[0] - crop)
        c = a[y:y + crop, x:x + crop]
        if random.random() < 0.5:
            c = c[:, ::-1]
        if random.random() < 0.5:
            c = c[::-1]
        k = random.randint(0, 3)
        if k:
            c = np.rot90(c, k)
        return np.ascontiguousarray(c)

    @staticmethod
    def _weak(t):
        return t

    @staticmethod
    def _strong(t):
        # aggressive photometric perturbation (geometry stays identical to weak)
        t = t * random.uniform(0.6, 1.5)
        m = t.mean(dim=(1, 2), keepdim=True)
        t = (t - m) * random.uniform(0.6, 1.5) + m
        g = t.mean(dim=0, keepdim=True)
        t = torch.lerp(g.expand_as(t), t, random.uniform(0.4, 1.4))
        if random.random() < 0.5:
            t = t + torch.randn_like(t) * random.uniform(0.01, 0.05)
        if random.random() < 0.3:                       # random grayscale
            t = t.mean(dim=0, keepdim=True).expand_as(t).clone()
        return t.clamp(0, 1)

    def __getitem__(self, idx):
        img = Image.open(os.path.join(self.root, "data_aug", self.files[idx])).convert("RGB")
        c = self._crop(img)
        base = torch.from_numpy(c.transpose(2, 0, 1).astype(np.float32)) / 255.0
        weak = normalize(self._weak(base.clone()))
        strong = normalize(self._strong(base.clone()))
        return {"weak": weak, "strong": strong}
