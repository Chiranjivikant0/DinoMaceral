"""Multi-seed queue runner for Kaggle sessions.

Runs the experiment queue in priority order inside a GPU time budget:
skips finished runs, resumes interrupted ones, evaluates on test after each
training, and prints the aggregate table at the end.

Session workflow (each new Kaggle session):
  1. Add your PREVIOUS notebook's output as an Input (Add Input -> Your Work),
     so finished runs and checkpoints carry over.
  2. !python run_seeds.py --root "{ROOT}" --budget_h 8
  3. Save Version when the session ends.

The script auto-imports prior results found anywhere under /kaggle/input.
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import time

# (job name, seed) in priority order; name -> command template
QUEUE = [
    ("dinov2_sup", 1), ("dinov2_sup", 2), ("dinov2_sup", 3), ("dinov2_sup", 4),
    ("segformer_b2", 1), ("segformer_b2", 2), ("segformer_b2", 3), ("segformer_b2", 4),
    ("dinov2_full", 1), ("dinov2_full", 2), ("dinov2_full", 3), ("dinov2_full", 4),
    ("dinov2_frozen", 1), ("dinov2_frozen", 2),
    ("dinov2_semi", 1), ("dinov2_semi", 2), ("dinov2_semi", 3), ("dinov2_semi", 4),
    ("unet", 1), ("unet", 2),
    ("deeplabv3p", 1), ("deeplabv3p", 2),
    ("u_maceralnet", 1), ("u_maceralnet", 2),
]
# rough hours per full run (P100/T4 with AMP); used only for budget planning
ETA_H = {"dinov2_sup": 5.0, "dinov2_semi": 5.5, "segformer_b2": 2.5,
         "unet": 3.0, "deeplabv3p": 2.0, "u_maceralnet": 4.5,
         "dinov2_full": 6.5, "dinov2_frozen": 4.0}


def cmd_for(name, seed, root, out, resume):
    if name.startswith("dinov2"):
        c = [sys.executable, "train_semi.py", "--seed", str(seed),
             "--root", root, "--out", out]
        if name == "dinov2_sup":
            c += ["--sup_only", "1"]
        elif name == "dinov2_frozen":
            c += ["--sup_only", "1", "--lora_r", "0"]
        elif name == "dinov2_full":
            c += ["--sup_only", "1", "--full_ft", "1", "--batch_size", "4"]
    else:
        c = [sys.executable, "train.py", "--model", name, "--seed", str(seed),
             "--root", root, "--out", out]
    if resume:
        c += ["--resume", resume]
    return c


def import_previous(work_runs):
    """Copy prior results/checkpoints from any /kaggle/input dataset."""
    for prev in glob.glob("/kaggle/input/**/runs/*_s*", recursive=True):
        rid = os.path.basename(prev)
        dst = os.path.join(work_runs, rid)
        os.makedirs(dst, exist_ok=True)
        done = os.path.exists(os.path.join(prev, "test_metrics.json"))
        for f in os.listdir(prev):
            src = os.path.join(prev, f)
            if os.path.isdir(src) or os.path.exists(os.path.join(dst, f)):
                continue
            small = f.endswith((".json", ".csv"))
            ckpt = f.endswith(".pt")
            if small or (ckpt and not done):     # checkpoints only if unfinished
                shutil.copy2(src, os.path.join(dst, f))
        if done:
            print(f"[import] {rid}: finished (metrics copied)")
        elif os.path.exists(os.path.join(dst, "last.pt")):
            print(f"[import] {rid}: unfinished, will resume")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--budget_h", type=float, default=8.0,
                    help="stop starting new jobs when the remaining budget "
                         "is below the job's estimated duration")
    ap.add_argument("--runs_dir", default="/kaggle/working/runs")
    ap.add_argument("--eta_scale", type=float, default=1.0,
                    help=">1 if your GPU is slower than estimated (e.g. T4: 1.5)")
    ap.add_argument("--only", default="",
                    help="comma-separated model names to restrict the queue, "
                         "e.g. --only dinov2_sup (one-model-at-a-time workflow)")
    ap.add_argument("--dry", type=int, default=0)
    a = ap.parse_args()
    queue = QUEUE
    if a.only:
        allow = {x.strip() for x in a.only.split(",")}
        queue = [(n, s) for n, s in QUEUE if n in allow]
        assert queue, f"--only {a.only} matched nothing"

    os.makedirs(a.runs_dir, exist_ok=True)
    import_previous(a.runs_dir)

    t0 = time.time()
    launched = 0
    for name, seed in queue:
        out = os.path.join(a.runs_dir, f"{name}_s{seed}")
        metrics = os.path.join(out, "test_metrics.json")
        if os.path.exists(metrics):
            print(f"[skip] {name}_s{seed}: already done")
            continue
        eta = ETA_H[name] * a.eta_scale
        left = a.budget_h - (time.time() - t0) / 3600
        resume = os.path.join(out, "last.pt")
        resume = resume if os.path.exists(resume) else ""
        if resume:
            eta *= 0.6                                   # partial credit for resume
        if eta > left:
            print(f"[defer] {name}_s{seed}: needs ~{eta:.1f}h, {left:.1f}h left - trying next")
            continue
        cmd = cmd_for(name, seed, a.root, out, resume)
        print(f"[run ] {' '.join(cmd)}", flush=True)
        if a.dry:
            continue
        rc = subprocess.run(cmd).returncode
        if rc != 0:
            print(f"[fail] {name}_s{seed} rc={rc} - continuing with next job")
            continue
        ev = [sys.executable, "eval.py", "--ckpt", os.path.join(out, "best.pt"),
              "--root", a.root, "--split", "test"]
        print(f"[eval] {' '.join(ev)}", flush=True)
        subprocess.run(ev)
        launched += 1

    print(f"\n[done] jobs completed this session: {launched}")
    subprocess.run([sys.executable, "summarize_runs.py",
                    "--glob", os.path.join(a.runs_dir, "*_s*", "test_metrics.json"),
                    "--ref", "dinov2_sup"])
    print("\nREMINDER: Save Version now so checkpoints/results persist, and add "
          "this notebook's output as an Input in your next session.")


if __name__ == "__main__":
    main()
