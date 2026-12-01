"""Sanity-check figure: PSFs, blurred images, and Wiener restorations.

    python scripts/demo_degradations.py --image path/to/image.png
    python scripts/demo_degradations.py            # uses matplotlib's sample photo

Saves outputs/figures/demo_degradations.png and prints PSNR/SSIM/band metrics.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deblur import config  # noqa: E402
from deblur.data import param_for_extent, to_float  # noqa: E402
from deblur.degrade import center_crop, make_eval_pair  # noqa: E402
from deblur.metrics import band_metrics, psnr, ssim  # noqa: E402
from deblur.psf import make_psf, psf_extent  # noqa: E402
from deblur.wiener import wiener_deconv  # noqa: E402


def load_image(path):
    from PIL import Image
    if path is None:
        path = Path(matplotlib.get_data_path()) / "sample_data" / "grace_hopper.jpg"
    img = np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
    h, w = img.shape
    c = config.EVAL_CROP
    if h < c or w < c:
        raise ValueError(f"image must be at least {c}x{c}")
    t, l = (h - c) // 2, (w - c) // 2
    return to_float(img[t:t + c, l:l + c])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=None)
    ap.add_argument("--noise", type=float, default=0.005)
    ap.add_argument("--out", default="outputs/figures/demo_degradations.png")
    args = ap.parse_args()

    big = torch.from_numpy(load_image(args.image))[None, None]
    cases = [("gaussian", 9), ("gaussian", 33), ("motion", 17), ("motion", 65), ("disk", 25)]
    g = torch.Generator().manual_seed(0)

    fig, ax = plt.subplots(4, len(cases), figsize=(3 * len(cases), 12))
    print(f"{'shape':9s} {'extent':>6s} {'ksize':>5s} | {'PSNR blur':>9s} {'PSNR wien':>9s} "
          f"{'SSIM wien':>9s} {'band err':>8s}")
    for j, (shape, ext) in enumerate(cases):
        k = make_psf(shape, param_for_extent(shape, ext), angle_deg=30.0)
        blurred, sharp = make_eval_pair(big, k, noise_sigma=args.noise, generator=g)
        nsr = max(args.noise ** 2 / 0.05, 1e-4)
        w_full = wiener_deconv(blurred[0, 0].numpy(), k, nsr=nsr)
        # score only the central PATCH x PATCH region (see config.EVAL_CONTEXT)
        b = center_crop(blurred, config.PATCH)[0, 0].numpy()
        s = sharp[0, 0].numpy()
        w = np.clip(center_crop(torch.from_numpy(w_full), config.PATCH).numpy(), 0, 1)
        bm = band_metrics(w, s, k)
        print(f"{shape:9s} {psf_extent(k):6.1f} {k.shape[0]:5d} | {psnr(b, s):9.2f} {psnr(w, s):9.2f} "
              f"{ssim(w, s):9.3f} {bm['band_rel_error']:8.3f}")
        ax[0, j].imshow(k, cmap="magma")
        ax[0, j].set_title(f"{shape}, extent {psf_extent(k):.0f}px\nkernel {k.shape[0]}x{k.shape[0]}")
        ax[1, j].imshow(s, cmap="gray", vmin=0, vmax=1); ax[1, j].set_title("sharp")
        ax[2, j].imshow(b, cmap="gray", vmin=0, vmax=1); ax[2, j].set_title(f"blurred  {psnr(b, s):.1f} dB")
        ax[3, j].imshow(w, cmap="gray", vmin=0, vmax=1); ax[3, j].set_title(f"Wiener  {psnr(w, s):.1f} dB")
    for a in ax.ravel():
        a.axis("off")
    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
