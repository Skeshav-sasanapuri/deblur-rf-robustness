"""Reproduce everything: train the four models, evaluate, make figures.

    python scripts/run_all.py                 # full run (~6-7 h on an RTX 3050 Ti laptop GPU)
    python scripts/run_all.py --iters 2000    # shorter run

Models that already have checkpoints/<model>/summary.json are skipped.
"""
import argparse
import subprocess
import sys
from pathlib import Path

# rf41 first: it is the quickest check that a deep model trains (the plain version did not)
MODELS = ["rf41", "rf21", "dil65", "rf81"]


def run(cmd):
    print("\n>>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--mc", type=int, default=10)
    args = ap.parse_args()
    py = sys.executable
    for m in MODELS:
        if (Path("checkpoints") / m / "summary.json").exists():
            print(f"skip {m} (already trained)")
            continue
        # --resume: if a previous run was interrupted, continue from its last checkpoint
        run([py, "scripts/train.py", "--model", m, "--iters", str(args.iters), "--resume"])
    run([py, "scripts/evaluate.py", "--mc", str(args.mc)])
    run([py, "scripts/make_figures.py"])


if __name__ == "__main__":
    main()
