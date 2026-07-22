"""
Prepare the public coal maceral dataset (Mendeley DOI 10.17632/mnh5hhg7r2.1)
for segmentation training.

Input (as organized by the user):
  data_aug/IMG_####_org.png   original photomicrographs (319, paired)
  data_aug/<other>.png        unlabeled originals (378)
  label_aug/IMG_####_lbl.png  color annotations (red=vitrinite, yellow=inertinite, blue=liptinite)

Output (created next to input folders):
  prepared/images/IMG_####.png      cropped originals
  prepared/masks/IMG_####.png       single-channel masks: 0=vitrinite 1=inertinite 2=liptinite 255=ignore
  prepared/metadata.csv             per-image stats (size, illumination, class fractions, dup group)
  prepared/dup_groups.csv           near-duplicate groups (keep together in one split!)
  prepared/unlabeled.csv            unlabeled files + illumination tag

Usage: python 01_prepare_dataset.py --root "<dataset folder>" [--start 1 --end 319]
"""
import argparse, csv, os, re
from pathlib import Path
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

PALETTE = np.array([[255, 0, 0], [255, 255, 0], [0, 0, 255], [0, 0, 0]], dtype=np.float32)
CLASS_OF = {0: 0, 1: 1, 2: 2, 3: 255}          # red, yellow, blue, black->ignore
OFF_PALETTE_DIST = 60.0                         # farther than this from every color -> ignore
CROP_MARGIN = 4                                 # px margin around annotated bbox

def quantize(lbl_rgb: np.ndarray) -> np.ndarray:
    flat = lbl_rgb.reshape(-1, 3).astype(np.float32)
    d = ((flat[:, None, :] - PALETTE[None]) ** 2).sum(-1)
    idx = d.argmin(1)
    mask = np.array([CLASS_OF[i] for i in range(4)], dtype=np.uint8)[idx]
    mask[np.sqrt(d.min(1)) > OFF_PALETTE_DIST] = 255
    return mask.reshape(lbl_rgb.shape[:2])

def best_rotation(org_l: np.ndarray, lbl_rgb: Image.Image) -> Image.Image:
    """For size-mismatched pairs: pick the 90-degree rotation whose black
    (crack/ignore) structure correlates best with dark pixels of the original."""
    cands = [lbl_rgb.transpose(Image.ROTATE_90), lbl_rgb.transpose(Image.ROTATE_270)]
    best, score = cands[0], -2.0
    dark = (org_l < np.percentile(org_l, 25)).astype(np.float32)
    for c in cands:
        if c.size != (org_l.shape[1], org_l.shape[0]):
            continue
        small = np.asarray(c.convert("RGB").resize((160, 120)))
        blk = (small.sum(2) < 90).astype(np.float32)
        d2 = np.asarray(Image.fromarray((dark * 255).astype(np.uint8)).resize((160, 120))) / 255.0
        s = float(np.corrcoef(blk.ravel(), d2.ravel())[0, 1])
        if s > score:
            best, score = c, s
    return best

def illumination(im: Image.Image) -> str:
    t = im.copy(); t.thumbnail((160, 160))
    a = np.asarray(t.convert("RGB"), np.float32) / 255.0
    v = a.max(2); s = (a.max(2) - a.min(2)) / (a.max(2) + 1e-6)
    return "fluor" if ((v < 0.25).mean() > 0.55 and ((s > 0.5) & (v > 0.35)).mean() > 0.01) else "white"

def dhash(im: Image.Image, s: int = 8) -> np.ndarray:
    a = np.asarray(im.convert("L").resize((s + 1, s)), np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=319)
    args = ap.parse_args()
    root = Path(args.root)
    out = root / "prepared"
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(exist_ok=True)

    rows, hashes = [], {}
    for i in range(args.start, args.end + 1):
        op, lp = root / "data_aug" / f"IMG_{i:04d}_org.png", root / "label_aug" / f"IMG_{i:04d}_lbl.png"
        if not (op.exists() and lp.exists()):
            print(f"[skip] {i}"); continue
        org, lbl = Image.open(op).convert("RGB"), Image.open(lp).convert("RGB")
        if org.size != lbl.size:                                   # 4 known rotated labels
            lbl = best_rotation(np.asarray(org.convert("L")), lbl)
            print(f"[rot ] {i}: label rotated to {lbl.size}")
        mask = quantize(np.asarray(lbl))
        ys, xs = np.where(mask != 255)
        if len(xs) == 0:
            print(f"[warn] {i}: empty annotation"); continue
        x0, x1 = max(xs.min() - CROP_MARGIN, 0), min(xs.max() + CROP_MARGIN, mask.shape[1] - 1)
        y0, y1 = max(ys.min() - CROP_MARGIN, 0), min(ys.max() + CROP_MARGIN, mask.shape[0] - 1)
        mask_c = mask[y0:y1 + 1, x0:x1 + 1]
        org_c = org.crop((x0, y0, x1 + 1, y1 + 1))
        Image.fromarray(mask_c).save(out / "masks" / f"IMG_{i:04d}.png")
        org_c.save(out / "images" / f"IMG_{i:04d}.png")
        tot = mask_c.size
        fr = [float((mask_c == c).sum()) / tot for c in (0, 1, 2)] + [float((mask_c == 255).sum()) / tot]
        hashes[i] = dhash(org_c)
        rows.append([i, org_c.width, org_c.height, illumination(org_c)] + [round(f, 4) for f in fr])

    # duplicate grouping (union-find over hamming<=6)
    ids = sorted(hashes)
    parent = {i: i for i in ids}
    def find(a):
        while parent[a] != a: parent[a] = parent[parent[a]]; a = parent[a]
        return a
    H = np.stack([hashes[i] for i in ids])
    for x in range(len(ids)):
        dist = (H[x + 1:] != H[x]).sum(1)
        for off in np.where(dist <= 6)[0]:
            a, b = find(ids[x]), find(ids[x + 1 + off])
            if a != b: parent[b] = a
    group = {i: find(i) for i in ids}

    mode = "a" if (args.start > 1 and (out / "metadata.csv").exists()) else "w"
    with open(out / "metadata.csv", mode, newline="") as f:
        w = csv.writer(f)
        if mode == "w":
            w.writerow(["id", "width", "height", "illumination", "frac_vitrinite", "frac_inertinite", "frac_liptinite", "frac_ignore", "dup_group"])
        for r in rows: w.writerow(r + [group.get(r[0], r[0])])
    with open(out / "dup_groups.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "dup_group"])
        for i in ids: w.writerow([i, group[i]])

    # unlabeled inventory (full run only)
    if args.start == 1 and args.end >= 319:
        with open(out / "unlabeled.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["file", "sample_prefix", "illumination"])
            for fn in sorted(os.listdir(root / "data_aug")):
                if "_org" in fn: continue
                pref = re.split(r"\d", fn, 1)[0]
                w.writerow([fn, pref, illumination(Image.open(root / "data_aug" / fn))])
    print(f"done: {len(rows)} pairs processed")

if __name__ == "__main__":
    main()
