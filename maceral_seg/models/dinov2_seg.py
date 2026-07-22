"""DINOv2 ViT-B/14 encoder (frozen + LoRA on qkv) with a light multi-layer
fusion decoder. Input sizes must be multiples of 14 (use crop/tile = 518).

Trainable params: LoRA adapters (~1.3M) + decoder (~3M); backbone 86M frozen.
Requires internet on first run (torch.hub download of dinov2 weights).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Wraps a frozen nn.Linear with a low-rank trainable delta."""

    def __init__(self, base: nn.Linear, r=8, alpha=16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.A = nn.Parameter(torch.zeros(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.A), self.B) * self.scale


class DinoV2Seg(nn.Module):
    OUT_LAYERS = (2, 5, 8, 11)

    def __init__(self, num_classes=3, lora_r=8, dim=256, hub_name="dinov2_vitb14_reg"):
        super().__init__()
        self.backbone = torch.hub.load("facebookresearch/dinov2", hub_name)
        for p in self.backbone.parameters():
            p.requires_grad = False
        if lora_r > 0:
            for blk in self.backbone.blocks:
                blk.attn.qkv = LoRALinear(blk.attn.qkv, r=lora_r)
        c = self.backbone.embed_dim                       # 768
        self.proj = nn.ModuleList([nn.Sequential(
            nn.Conv2d(c, dim, 1, bias=False), nn.BatchNorm2d(dim), nn.ReLU(inplace=True))
            for _ in self.OUT_LAYERS])
        self.fuse = nn.Sequential(
            nn.Conv2d(dim * len(self.OUT_LAYERS), dim, 1, bias=False),
            nn.BatchNorm2d(dim), nn.ReLU(inplace=True),
            nn.Conv2d(dim, dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(dim), nn.ReLU(inplace=True))
        def up_block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout), nn.ReLU(inplace=True))
        self.up1 = up_block(dim, 192)      # 1/14 -> 1/7
        self.up2 = up_block(192, 128)      # 1/7  -> ~1/3.5
        self.up3 = up_block(128, 96)       # -> ~1/1.75
        self.head = nn.Conv2d(96, num_classes, 1)

    def forward(self, x):
        H, W = x.shape[-2:]
        feats = self.backbone.get_intermediate_layers(
            x, n=self.OUT_LAYERS, reshape=True)           # list of B,768,h,w (h=H/14)
        maps = [proj(f) for proj, f in zip(self.proj, feats)]
        y = self.fuse(torch.cat(maps, dim=1))
        y = self.up1(F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=False))
        y = self.up2(F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=False))
        y = self.up3(F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=False))
        y = self.head(y)
        return F.interpolate(y, size=(H, W), mode="bilinear", align_corners=False)
