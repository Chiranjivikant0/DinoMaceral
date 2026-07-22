"""Vanilla U-Net (Ronneberger 2015 style, BN + padded convs)."""
import torch
import torch.nn as nn


def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    def __init__(self, num_classes=3, base=64, in_ch=3, block=conv_block):
        super().__init__()
        chs = [base, base * 2, base * 4, base * 8, base * 16]
        self.enc = nn.ModuleList()
        c_prev = in_ch
        for c in chs:
            self.enc.append(block(c_prev, c))
            c_prev = c
        self.pool = nn.MaxPool2d(2)
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        for i in range(len(chs) - 1, 0, -1):
            self.up.append(nn.ConvTranspose2d(chs[i], chs[i - 1], 2, stride=2))
            self.dec.append(block(chs[i], chs[i - 1]))
        self.head = nn.Conv2d(chs[0], num_classes, 1)

    def forward(self, x):
        feats = []
        for i, blk in enumerate(self.enc):
            x = blk(x if i == 0 else self.pool(x))
            feats.append(x)
        x = feats[-1]
        for j, (up, dec) in enumerate(zip(self.up, self.dec)):
            skip = feats[-2 - j]
            x = up(x)
            x = dec(torch.cat([x, skip], dim=1))
        return self.head(x)
