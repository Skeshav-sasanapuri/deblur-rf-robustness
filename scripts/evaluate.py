"""Run the full stress-test suite on the trained models and the Wiener reference.

    python scripts/evaluate.py                       # all models in checkpoints/
    python scripts/evaluate.py --models rf21 --n-images 20 --mc 5   # quick check

For every condition in deblur/stress.py and every test image:
  * blurred input, Wiener (true PSF, regularization tuned per condition on the
    validation images), and each CNN are scored on the central 128x128 region
  * each CNN is also run with Monte Carlo dropout (--mc samples): the mean
    prediction is scored too, and the per-pixel std is the uncertainty
Writes results/per_image.csv and results/examples/*.npz (for figures).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deblur import config  # noqa: E402
from deblur.data import fixed_crops, split_files  # noqa: E402
from deblur.degrade import center_crop, make_eval_pair  # noqa: E402
from deblur.metrics import band_metrics, psnr, ssim  # noqa: E402
from deblur.models import build_model, enable_mc_dropout  # noqa: E402
from deblur.psf import psf_extent  # noqa: E402
from deblur.stress import build_conditions, condition_kernel  # noqa: E402
from deblur.wiener import wiener_deconv  # noqa: E402

NSR_GRID = np.logspace(-5, -1, 9)
EXAMPLE_CONDS = {("gaussian", 25, "sweep"), ("gaussian", 65, "sweep"), ("gaussian", 97, "sweep"),
                 ("motion", 33, "sweep"), ("motion", 81, "sweep"), ("motion", 113, "sweep"),
                 ("disk", 49, "shape")}
N_EXAMPLES = 4


def eval_inputs(crops, cond, idxs, seed_offset=0):
    """Blurred full images, sharp centers and kernels for one condition."""
    out = []
    for i in idxs:
        k = condition_kernel(cond, i + seed_offset)
        g = torch.Generator().manual_seed(100_000 * (cond["id"] + 1) + i + seed_offset)
        b, s = make_eval_pair(crops[i:i + 1], k, cond["noise"], generator=g)
        out.append((b, s, k))
    return out


def metrics_row(pred, sharp, k):
    pred = np.clip(pred, 0, 1)
    bm = band_metrics(pred, sharp, k)
    return {"psnr": psnr(pred, sharp), "ssim": ssim(pred, sharp), "band_rel_error": bm["band_rel_error"],
            "band_energy_ratio": bm["band_energy_ratio"], "band_frac": bm["band_frac"]}


def wiener_center(b, k, nsr):
    w = wiener_deconv(b[0, 0].numpy(), k, nsr)
    return center_crop(torch.from_numpy(w), config.PATCH).numpy()


def tune_wiener(val_crops, conds):
    """Best NSR per condition, chosen by mean PSNR on the validation images."""
    best = {}
    for c in conds:
        items = eval_inputs(val_crops, c, range(len(val_crops)), seed_offset=10_000)
        scores = [np.mean([psnr(np.clip(wiener_center(b, k, nsr), 0, 1), s[0, 0].numpy())
                           for b, s, k in items]) for nsr in NSR_GRID]
        best[c["id"]] = float(NSR_GRID[int(np.argmax(scores))])
    return best


@torch.no_grad()
def run_model(model, blurred, n_mc, device):
    """Deterministic output, MC-dropout mean and std (all central PATCH x PATCH)."""
    need = config.PATCH + model.rf - 1
    x = center_crop(blurred, min(need, blurred.shape[-1])).to(device)
    model.eval()
    det = center_crop(model(x), config.PATCH)[0, 0].float().cpu().numpy()
    if n_mc <= 0:
        return det, None, None
    enable_mc_dropout(model)
    samples = center_crop(model(x.repeat(n_mc, 1, 1, 1)), config.PATCH)[:, 0].float()
    model.eval()
    samples = samples.clamp(0, 1)
    return det, samples.mean(0).cpu().numpy(), samples.std(0).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--ckpt", default="checkpoints")
    ap.add_argument("--n-images", type=int, default=100)
    ap.add_argument("--mc", type=int, default=10)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    (out / "examples").mkdir(parents=True, exist_ok=True)
    names = args.models or sorted(p.name for p in Path(args.ckpt).iterdir() if (p / "best.pt").exists())
    models = {}
    for n in names:
        ck = torch.load(Path(args.ckpt) / n / "best.pt", map_location=device)
        m = build_model(ck["model"], dropout=ck.get("dropout", 0.1)).to(device)
        m.load_state_dict(ck["state_dict"])
        models[n] = m
    print("models:", list(models), "| device:", device)

    _, val_files, test_files = split_files()
    test_crops, test_meta = fixed_crops(test_files[:args.n_images], seed=0)
    # 12 validation images are enough to pick one regularization value per condition
    val_crops, _ = fixed_crops(val_files[:12], seed=123)
    conds = build_conditions()

    nsr_path = out / "wiener_nsr.json"
    if nsr_path.exists():
        nsr = {int(k): v for k, v in json.loads(nsr_path.read_text()).items()}
    else:
        print("tuning Wiener regularization on validation images ...")
        nsr = tune_wiener(val_crops, conds)
        nsr_path.write_text(json.dumps(nsr, indent=1))

    f = open(out / "per_image.csv", "w", newline="")
    writer = None
    for ci, c in enumerate(conds):
        items = eval_inputs(test_crops, c, range(len(test_crops)))
        ex = (c["shape"], c["extent"], c["group"]) in EXAMPLE_CONDS
        ex_store = {}
        for i, (b, s, k) in enumerate(items):
            s0 = s[0, 0].numpy()
            base = {"cond_id": c["id"], "group": c["group"], "shape": c["shape"], "extent": c["extent"],
                    "measured_extent": round(psf_extent(k), 2), "noise": c["noise"],
                    "in_train_range": c["in_train_range"], "image": test_meta[i][0]}
            rows = []
            bc = center_crop(b, config.PATCH)[0, 0].numpy()
            rows.append({**base, "method": "blurred", **metrics_row(bc, s0, k)})
            wc = wiener_center(b, k, nsr[c["id"]])
            rows.append({**base, "method": "wiener", **metrics_row(wc, s0, k)})
            if ex and i < N_EXAMPLES:
                ex_store[f"sharp_{i}"], ex_store[f"blurred_{i}"], ex_store[f"wiener_{i}"] = s0, bc, np.clip(wc, 0, 1)
                ex_store[f"kernel_{i}"] = k
            for n, m in models.items():
                det, mc_mean, mc_std = run_model(m, b, args.mc, device)
                r = {**base, "method": n, **metrics_row(det, s0, k)}
                if mc_mean is not None:
                    err = np.abs(mc_mean - s0)
                    r.update({"mc_psnr": psnr(mc_mean, s0), "unc_mean": float(mc_std.mean()),
                              "unc_err_corr": float(np.corrcoef(mc_std.ravel(), err.ravel())[0, 1])})
                    if ex and i < N_EXAMPLES:
                        ex_store[f"{n}_unc_{i}"] = mc_std
                rows.append(r)
                if ex and i < N_EXAMPLES:
                    ex_store[f"{n}_{i}"] = np.clip(det, 0, 1)
            for r in rows:
                if writer is None:
                    fields = list(rows[0]) + ["mc_psnr", "unc_mean", "unc_err_corr"]
                    writer = csv.DictWriter(f, fieldnames=fields, restval="")
                    writer.writeheader()
                writer.writerow(r)
        f.flush()
        if ex_store:
            np.savez_compressed(out / "examples" / f"{c['group']}_{c['shape']}_{c['extent']}.npz", **ex_store)
        print(f"[{ci + 1}/{len(conds)}] {c['group']:5s} {c['shape']:8s} extent {c['extent']:3d} "
              f"noise {c['noise']:.3f} done", flush=True)
    f.close()
    print("saved", out / "per_image.csv")


if __name__ == "__main__":
    main()
