"""Re-implementation of U-maceralnet (Xu et al., IJCPU 2026).

U-Net backbone with:
  - Dynamic Snake Convolution (DSConv, Qi et al. ICCV 2023) in encoder blocks
  - External Attention (Guo et al., 2021) on skip connections

The original paper does not release code; this follows its Fig. 2 description:
encoder/decoder U-Net, DSConv-augmented feature extraction, external attention
embedded in skips. Kernel size 9 for DSConv (paper's Eq. 2-3, c in {0..4}).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DSConv(nn.Module):
    """Dynamic snake convolution along one axis (morph 0=x, 1=y), kernel k."""

    def __init__(self, cin, cout, k=9, morph=0, extend_scope=1.0):
        super().__init__()
        self.k, self.morph, self.scope = k, morph, extend_scope
        self.offset_conv = nn.Conv2d(cin, 2 * k, 3, padding=1)
        self.bn_off = nn.BatchNorm2d(2 * k)
        if morph == 0:
            self.dsc_conv = nn.Conv2d(cin, cout, (k, 1), stride=(k, 1))
        else:
            self.dsc_conv = nn.Conv2d(cin, cout, (1, k), stride=(1, k))
        self.bn = nn.BatchNorm2d(cout)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        off = torch.tanh(self.bn_off(self.offset_conv(x)))          # B,2k,H,W in (-1,1)
        feat = self._deform_sample(x, off)
        out = self.dsc_conv(feat)
        return self.act(self.bn(out))

    def _deform_sample(self, x, off):
        B, C, H, W = x.shape
        k = self.k
        dev = x.device
        half = k // 2
        yy, xx = torch.meshgrid(
            torch.arange(H, device=dev, dtype=x.dtype),
            torch.arange(W, device=dev, dtype=x.dtype), indexing="ij")
        base_y = yy[None].expand(B, H, W)
        base_x = xx[None].expand(B, H, W)
        off = off.view(B, 2, k, H, W)
        off_main = off[:, 0]                                        # offsets along snake axis
        # cumulative offsets from center outward (snake bending)
        idx = torch.arange(k, device=dev, dtype=x.dtype) - half     # -half..half
        cum = torch.zeros_like(off_main)
        for j in range(half + 1, k):
            cum[:, j] = cum[:, j - 1] + off_main[:, j] * self.scope
        for j in range(half - 1, -1, -1):
            cum[:, j] = cum[:, j + 1] + off_main[:, j] * self.scope
        if self.morph == 0:   # kernel extends along y, bends in x
            ys = base_y[:, None] + idx.view(1, k, 1, 1)
            xs = base_x[:, None] + cum
        else:                 # kernel extends along x, bends in y
            ys = base_y[:, None] + cum
            xs = base_x[:, None] + idx.view(1, k, 1, 1)
        gx = xs / max(W - 1, 1) * 2 - 1                             # B,k,H,W
        gy = ys / max(H - 1, 1) * 2 - 1
        if self.morph == 0:
            # H-major, k-minor rows: row h*k+kk -> conv (k,1) stride (k,1) sees
            # the k snake positions of pixel h contiguously.
            grid = torch.stack([gx, gy], dim=-1).permute(0, 2, 1, 3, 4).reshape(B, H * k, W, 2)
            samp = F.grid_sample(x, grid, mode="bilinear", padding_mode="border",
                                 align_corners=True)                # B,C,H*k,W
            return samp                                             # conv (k,1) stride (k,1) -> H,W
        # morph == 1: W-major, k-minor columns for conv (1,k) stride (1,k)
        grid = torch.stack([gx, gy], dim=-1).permute(0, 2, 3, 1, 4).reshape(B, H, W * k, 2)
        samp = F.grid_sample(x, grid, mode="bilinear", padding_mode="border",
                             align_corners=True)                    # B,C,H,W*k
        return samp                                                 # conv (1,k) stride (1,k) -> H,W


class DSConvBlock(nn.Module):
    """Standard conv + x-snake + y-snake fused (1x1), as encoder feature extractor."""

    def __init__(self, cin, cout):
        super().__init__()
        self.std = nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                                 nn.BatchNorm2d(cout), nn.ReLU(inplace=True))
        self.sx = DSConv(cin, cout, k=9, morph=0)
        self.sy = DSConv(cin, cout, k=9, morph=1)
        self.fuse = nn.Sequential(nn.Conv2d(3 * cout, cout, 1, bias=False),
                                  nn.BatchNorm2d(cout), nn.ReLU(inplace=True))
        self.conv2 = nn.Sequential(nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                                   nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    def forward(self, x):
        f = self.fuse(torch.cat([self.std(x), self.sx(x), self.sy(x)], dim=1))
        return self.conv2(f)


class ExternalAttention(nn.Module):
    """External attention with double normalization (Guo et al. 2021)."""

    def __init__(self, c, m=64):
        super().__init__()
        self.mk = nn.Linear(c, m, bias=False)
        self.mv = nn.Linear(m, c, bias=False)
        self.norm = nn.LayerNorm(c)

    def forward(self, x):
        B, C, H, W = x.shape
        f = x.flatten(2).transpose(1, 2)          # B,N,C
        attn = self.mk(f)                         # B,N,M
        attn = attn.softmax(dim=1)
        attn = attn / (attn.sum(dim=2, keepdim=True) + 1e-9)
        out = self.mv(attn)                       # B,N,C
        out = self.norm(out + f)
        return out.transpose(1, 2).reshape(B, C, H, W)


def plain_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UMaceralNet(nn.Module):
    def __init__(self, num_classes=3, base=32):
        super().__init__()
        chs = [base, base * 2, base * 4, base * 8, base * 16]
        self.enc = nn.ModuleList()
        c_prev = 3
        for d, c in enumerate(chs):
            self.enc.append(DSConvBlock(c_prev, c) if d < 3 else plain_block(c_prev, c))
            c_prev = c
        self.pool = nn.MaxPool2d(2)
        self.ea = nn.ModuleList([ExternalAttention(c) for c in chs[:-1]])
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        for i in range(len(chs) - 1, 0, -1):
            self.up.append(nn.ConvTranspose2d(chs[i], chs[i - 1], 2, stride=2))
            self.dec.append(plain_block(chs[i], chs[i - 1]))
        self.head = nn.Conv2d(chs[0], num_classes, 1)

    def forward(self, x):
        feats = []
        for i, blk in enumerate(self.enc):
            x = blk(x if i == 0 else self.pool(x))
            feats.append(x)
        x = feats[-1]
        for j, (up, dec) in enumerate(zip(self.up, self.dec)):
            lvl = len(feats) - 2 - j
            skip = self.ea[lvl](feats[lvl])
            x = up(x)
            x = dec(torch.cat([x, skip], dim=1))
        return self.head(x)
