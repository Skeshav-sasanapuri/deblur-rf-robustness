"""Train one deblurring CNN.

    python scripts/train.py --model rf21
    python scripts/train.py --model rf81 --iters 30000

Every batch: random sharp crops -> random Gaussian/motion PSF per image
(extent 1-81 px) + random noise (std 0-0.01) -> L1 loss on the 128x128 patch.
Validation (50 held-out DIV2K train images, fixed blurs) is scored on the image
center only, like the final evaluation. Saves to checkpoints/<model>/.
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deblur import config  # noqa: E402
from deblur.data import KernelSampler, RandomCrops, fixed_crops, param_for_extent, split_files  # noqa: E402
from deblur.degrade import center_crop, degrade, make_eval_pair  # noqa: E402
from deblur.models import build_model, count_params  # noqa: E402
from deblur.psf import make_psf  # noqa: E402
from deblur.receptive_field import erf_diameter  # noqa: E402

VAL_CONDS = [("gaussian", 9), ("gaussian", 33), ("gaussian", 65),
             ("motion", 17), ("motion", 49), ("motion", 81)]
VAL_NOISE = 0.005


def model_input_crop(blurred, rf):
    """Crop the blurred image to PATCH + rf - 1: the central PATCH output pixels
    then see exactly the same input as with the full image (saves compute)."""
    need = config.PATCH + rf - 1
    return center_crop(blurred, min(need, blurred.shape[-1]))


def build_val_set(val_files, rf, device):
    crops, _ = fixed_crops(val_files, seed=123)
    g = torch.Generator().manual_seed(123)
    rng = np.random.default_rng(123)
    sets = []
    for shape, ext in VAL_CONDS:
        xs, ys = [], []
        for i in range(len(crops)):
            angle = float(rng.uniform(0, 180)) if shape == "motion" else 0.0
            k = make_psf(shape, param_for_extent(shape, ext, angle), angle)
            b, s = make_eval_pair(crops[i:i + 1], k, VAL_NOISE, generator=g)
            xs.append(model_input_crop(b, rf))
            ys.append(s)
        sets.append((f"{shape}{ext}", torch.cat(xs).to(device), torch.cat(ys).to(device)))
    return sets


@torch.no_grad()
def validate(model, val_sets, bs=10):
    model.eval()
    res = {}
    for name, xs, ys in val_sets:
        ps = []
        for i in range(0, len(xs), bs):
            out = center_crop(model(xs[i:i + bs]).float(), config.PATCH).clamp(0, 1)
            mse = ((out - ys[i:i + bs]) ** 2).mean(dim=(1, 2, 3))
            ps.append(10 * torch.log10(1 / mse))
        res[name] = torch.cat(ps).mean().item()
    model.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--extent-max", type=float, default=config.TRAIN_EXTENT[1])
    ap.add_argument("--resume", action="store_true", help="continue from checkpoints/<model>/resume.pt if it exists")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda" and not args.no_amp
    out_dir = Path(args.out) / args.model
    out_dir.mkdir(parents=True, exist_ok=True)

    train_files, val_files, _ = split_files()
    model = build_model(args.model, dropout=args.dropout).to(device)
    print(f"{args.model}: {count_params(model):,} params, RF {model.rf}, device {device}, "
          f"{len(train_files)} train / {len(val_files)} val images")

    sampler = KernelSampler(extent_range=(config.TRAIN_EXTENT[0], args.extent_max), seed=args.seed)
    noise_rng = np.random.default_rng(args.seed + 1)
    val_sets = build_val_set(val_files, model.rf, device)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda it: min(1.0, (it + 1) / args.warmup) *
                                              0.5 * (1 + math.cos(math.pi * min(it, args.iters) / args.iters)))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # ---- resume after an interruption (power loss etc.): resume.pt is written at every validation
    resume_path = out_dir / "resume.pt"
    start, best, prev_min = 0, -1.0, 0.0
    if args.resume and resume_path.exists():
        rs = torch.load(resume_path, map_location="cpu", weights_only=False)  # RNG states must stay on CPU
        model.load_state_dict(rs["state_dict"])
        opt.load_state_dict(rs["opt"])
        sched.load_state_dict(rs["sched"])
        scaler.load_state_dict(rs["scaler"])
        sampler.rng.bit_generator.state = rs["kernel_rng"]
        noise_rng.bit_generator.state = rs["noise_rng"]
        torch.set_rng_state(rs["torch_rng"])
        if device == "cuda" and rs.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(rs["cuda_rng"])
        start, best, prev_min = rs["iter"], rs["best"], rs["time_min"]
        print(f"resuming from iteration {start} (best val {best:.2f})", flush=True)

    # crops are seeded per sample index, so skipping the first start*batch indices
    # gives exactly the same remaining data stream as an uninterrupted run
    ds = RandomCrops(train_files, n_per_epoch=args.iters * args.batch, seed=args.seed)
    ds_rest = Subset(ds, range(start * args.batch, args.iters * args.batch))
    dl = DataLoader(ds_rest, batch_size=args.batch, shuffle=False, num_workers=args.workers,
                    pin_memory=device == "cuda", persistent_workers=args.workers > 0, drop_last=True)

    hist_path = out_dir / "history.csv"
    resumed = start > 0 and hist_path.exists()
    hist = open(hist_path, "a" if resumed else "w", newline="")
    writer = None
    t0, run_loss = time.time() - prev_min * 60, 0.0
    model.train()
    for it, big in enumerate(dl, start=start):
        big = big.to(device, non_blocking=True)
        kernels = [sampler.sample()[0] for _ in range(big.shape[0])]
        sig = torch.from_numpy(noise_rng.uniform(*config.TRAIN_NOISE, size=big.shape[0]).astype(np.float32)).to(device)
        blurred, sharp = degrade(big, kernels, config.PATCH, noise_sigma=sig)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            out = model(blurred)
        loss = F.l1_loss(out.float(), sharp)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        run_loss += loss.item()

        step = it + 1
        if step % 100 == 0:
            el = time.time() - t0
            print(f"it {step:6d}/{args.iters}  loss {run_loss / 100:.4f}  lr {sched.get_last_lr()[0]:.2e}  "
                  f"{step / el:.2f} it/s  eta {(args.iters - step) / (step / el) / 60:.0f} min", flush=True)
            run_loss = 0.0
        if step % args.val_every == 0 or step == args.iters:
            res = validate(model, val_sets)
            mean = float(np.mean(list(res.values())))
            row = {"iter": step, "time_min": round((time.time() - t0) / 60, 2), "val_psnr": round(mean, 3),
                   **{k: round(v, 3) for k, v in res.items()}}
            if writer is None:
                writer = csv.DictWriter(hist, fieldnames=list(row))
                if not resumed:
                    writer.writeheader()
            writer.writerow(row)
            hist.flush()
            print("  val " + "  ".join(f"{k} {v:.2f}" for k, v in res.items()) + f"  | mean {mean:.2f}", flush=True)
            if mean > best:
                best = mean
                torch.save({"model": args.model, "state_dict": model.state_dict(), "iter": step,
                            "dropout": args.dropout, "val_psnr": mean}, out_dir / "best.pt")
            # full training state for --resume (written to a temp file first, so a
            # power cut during saving cannot corrupt the previous one)
            tmp = out_dir / "resume.pt.tmp"
            torch.save({"state_dict": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "scaler": scaler.state_dict(), "kernel_rng": sampler.rng.bit_generator.state,
                        "noise_rng": noise_rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state() if device == "cuda" else None,
                        "iter": step, "best": best, "time_min": (time.time() - t0) / 60}, tmp)
            os.replace(tmp, resume_path)
        if step >= args.iters:
            break
    hist.close()
    torch.save({"model": args.model, "state_dict": model.state_dict(), "iter": step,
                "dropout": args.dropout}, out_dir / "last.pt")

    # effective receptive field of the trained (best) model
    ck = torch.load(out_dir / "best.pt", map_location=device)
    model.load_state_dict(ck["state_dict"])
    erf, erf_map = erf_diameter(model.float(), n_inputs=16, device=device)
    np.save(out_dir / "erf_map.npy", erf_map)
    summary = {"model": args.model, "params": count_params(model), "rf": model.rf, "erf95_trained": erf,
               "best_val_psnr": best, "best_iter": ck["iter"], "iters": args.iters, "batch": args.batch,
               "lr": args.lr, "dropout": args.dropout, "train_minutes": round((time.time() - t0) / 60, 1),
               "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu", "seed": args.seed}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
