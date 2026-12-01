"""Print parameter count, theoretical RF, and effective RF for each model.

    python scripts/model_summary.py

The ERF here is measured on an *untrained* model; it should be re-measured
after training (the training script will do that) since training changes it.
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deblur.models import CONFIGS, build_model, count_params  # noqa: E402
from deblur.receptive_field import erf_diameter  # noqa: E402


def main():
    torch.manual_seed(0)
    print(f"{'model':7s} {'layers':>6s} {'params':>9s} {'RF':>4s} {'ERF95 (untrained)':>18s}")
    for name in CONFIGS:
        m = build_model(name)
        erf, _ = erf_diameter(m, n_inputs=4)
        print(f"{name:7s} {len(m.dilations) + 2:6d} {count_params(m):9,d} {m.rf:4d} {erf:18.1f}")


if __name__ == "__main__":
    main()
