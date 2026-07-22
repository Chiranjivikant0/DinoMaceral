"""Aggregate multi-seed results: mean ± std per model + Wilcoxon vs a reference.

  python summarize_runs.py --glob "runs/*_s*/test_metrics.json" --ref segformer_b2
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict

KEYS = ["mIoU", "overall_PA", "IoU_vitrinite", "IoU_inertinite", "IoU_liptinite",
        "mBF1", "MAE_pct_vitrinite", "MAE_pct_inertinite", "MAE_pct_liptinite"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="runs/*_s*/test_metrics.json")
    ap.add_argument("--ref", default="")
    a = ap.parse_args()

    runs = defaultdict(dict)   # model -> seed -> metrics
    for path in glob.glob(a.glob):
        m = re.match(r"(.+)_s(\d+)$", os.path.basename(os.path.dirname(path)))
        if not m:
            continue
        runs[m.group(1)][int(m.group(2))] = json.load(open(path))

    import statistics as st
    table = {}
    for model, seeds in sorted(runs.items()):
        vals = {k: [seeds[s][k] for s in sorted(seeds)] for k in KEYS}
        table[model] = {k: (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0) for k, v in vals.items()}
        print(f"\n{model}  (n={len(seeds)} seeds: {sorted(seeds)})")
        for k in KEYS:
            mu, sd = table[model][k]
            scale = 100 if not k.startswith("MAE") else 1
            print(f"  {k:22s} {mu*scale:6.2f} ± {sd*scale:4.2f}")

    if a.ref and a.ref in runs:
        try:
            from scipy.stats import wilcoxon
        except ImportError:
            print("\n(scipy not available - skipping Wilcoxon)")
            return
        print(f"\nWilcoxon signed-rank on per-seed mIoU vs {a.ref}:")
        ref_seeds = runs[a.ref]
        for model, seeds in sorted(runs.items()):
            if model == a.ref:
                continue
            common = sorted(set(seeds) & set(ref_seeds))
            if len(common) < 5:
                print(f"  {model}: need >=5 common seeds (have {len(common)})")
                continue
            x = [seeds[s]["mIoU"] for s in common]
            y = [ref_seeds[s]["mIoU"] for s in common]
            stat, pval = wilcoxon(x, y)
            print(f"  {model}: p={pval:.4f}")


if __name__ == "__main__":
    main()
