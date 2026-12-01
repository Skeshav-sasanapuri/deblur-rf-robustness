"""Basic correctness checks.  Run with:  python -m pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deblur import config  # noqa: E402
from deblur.data import param_for_extent  # noqa: E402
from deblur.degrade import blur_valid, blur_valid_fft, center_crop, degrade, make_eval_pair  # noqa: E402
from deblur.metrics import band_metrics, psnr, ssim  # noqa: E402
from deblur.models import CONFIGS, build_model  # noqa: E402
from deblur.psf import delta_psf, make_psf, motion_psf, psf_extent  # noqa: E402
from deblur.receptive_field import erf_map  # noqa: E402
from deblur.stress import build_conditions, condition_kernel  # noqa: E402
from deblur.wiener import wiener_deconv  # noqa: E402


@pytest.mark.parametrize("shape,p", [("gaussian", 3.0), ("motion", 21.0), ("disk", 7.0)])
def test_psf_normalized_odd_centered(shape, p):
    k = make_psf(shape, p, angle_deg=37)
    assert k.shape[0] % 2 == 1 and k.shape[0] == k.shape[1]
    assert abs(k.sum() - 1) < 1e-5 and k.min() >= 0
    y, x = np.mgrid[0:k.shape[0], 0:k.shape[1]]
    c = k.shape[0] // 2
    assert abs((k * y).sum() - c) < 0.05 and abs((k * x).sum() - c) < 0.05


def test_extent_inversion():
    for shape in ["gaussian", "motion", "disk"]:
        for e in [5, 25, 65, 113]:
            for angle in [0, 10, 63]:
                k = make_psf(shape, param_for_extent(shape, e, angle), angle)
                # motion kernels on a pixel grid have small (<~1.6 px) jumps in
                # extent at some angles, so exact hits are not always possible
                assert abs(psf_extent(k) - e) < 1.0, (shape, e, angle, psf_extent(k))


def test_motion_length_matches_extent():
    k = motion_psf(41, 0)
    assert 38 <= psf_extent(k) <= 42


def test_blur_delta_is_identity():
    x = torch.rand(2, 1, 40, 40)
    out = blur_valid(x, [delta_psf(), delta_psf()])
    assert torch.allclose(out, x)


def test_blur_matches_true_convolution():
    # asymmetric kernel catches a missing flip
    k = np.zeros((5, 5), np.float32)
    k[2, 2], k[2, 4] = 0.5, 0.5
    x = torch.zeros(1, 1, 21, 21)
    x[0, 0, 10, 10] = 1
    out = blur_valid(x, [k])  # 17x17, original center now at (8, 8)
    # convolution with an impulse reproduces the kernel itself around the impulse
    assert torch.allclose(out[0, 0, 6:11, 6:11], torch.from_numpy(k))


def test_fft_blur_equals_direct_blur():
    big = torch.rand(3, 1, 120, 120, dtype=torch.float64)
    ks = [make_psf("gaussian", 3.0), make_psf("motion", 25, 33), make_psf("disk", 6)]
    a = blur_valid(big, ks)
    b = blur_valid_fft(big, ks)
    assert a.shape == b.shape
    assert torch.max(torch.abs(a - b)) < 1e-5


def test_degrade_shapes_and_largest_test_kernel_fits():
    big = torch.rand(3, 1, config.CROP, config.CROP)
    ks = [make_psf("gaussian", 1.0), make_psf("motion", 30, 45), make_psf("disk", 5)]
    b, s = degrade(big, ks, config.PATCH, noise_sigma=0.01)
    assert b.shape == s.shape == (3, 1, config.PATCH, config.PATCH)
    largest = max(condition_kernel(c, 0).shape[0] for c in build_conditions())
    assert largest <= 2 * config.MARGIN + 1, largest
    # at evaluation, scored pixels keep at least RF/2 (largest model) of context
    blurred_size = config.EVAL_CROP - largest + 1
    assert (blurred_size - config.PATCH) // 2 >= 81 // 2


def test_eval_pair_alignment():
    """Delta blur + no noise: the center of the blurred image must equal the sharp center."""
    big = torch.rand(1, 1, config.EVAL_CROP, config.EVAL_CROP)
    k = np.zeros((31, 31), np.float32)
    k[15, 15] = 1
    b, s = make_eval_pair(big, k)
    assert torch.allclose(center_crop(b, config.PATCH), s, atol=1e-5)  # FFT float32 rounding


@pytest.mark.parametrize("shape,extent,min_gain", [
    ("gaussian", 9, 3.0), ("motion", 25, 3.0),
    # a very wide Gaussian removes most high frequencies for good, so even the
    # ideal linear inverse can only gain a little; it just must not hurt
    ("gaussian", 49, 0.0)])
def test_wiener_recovers_noiseless_blur(shape, extent, min_gain):
    rng = np.random.default_rng(0)
    n = config.EVAL_CROP
    img = rng.random((n, n)).astype(np.float32)
    img = F.avg_pool2d(torch.from_numpy(img)[None, None], 5, 1, 2)[0, 0].numpy()  # smoother image
    k = make_psf(shape, param_for_extent(shape, extent, 20), 20)
    b, s = make_eval_pair(torch.from_numpy(img)[None, None], k)
    bc = center_crop(b[0, 0], config.PATCH)
    # regularization is tuned per condition in the real evaluation; take the best here
    best = max(psnr(center_crop(torch.from_numpy(wiener_deconv(b[0, 0].numpy(), k, nsr)),
                                config.PATCH), s)
               for nsr in [1e-5, 1e-4, 1e-3, 1e-2])
    assert best > psnr(bc, s) + min_gain, (best, psnr(bc, s))


def test_metrics_basic():
    a = np.random.default_rng(0).random((64, 64))
    assert psnr(a, a) == float("inf")
    assert abs(ssim(a, a) - 1) < 1e-9
    k = make_psf("gaussian", 4.0)
    bm = band_metrics(a, a, k)
    assert bm["band_rel_error"] == 0 and abs(bm["band_energy_ratio"] - 1) < 1e-12
    bz = band_metrics(np.full_like(a, a.mean()), a, k)  # predicting nothing there
    assert abs(bz["band_rel_error"] - 1) < 1e-9 and bz["band_energy_ratio"] < 1e-9


def test_otf_wraps_large_kernels():
    """OTF of a kernel larger than the grid = exact frequency response at grid frequencies."""
    from deblur.wiener import psf_to_otf
    k = make_psf("gaussian", 12.0)  # 73 x 73
    n = 32
    H = psf_to_otf(k, (n, n))
    r = k.shape[0] // 2
    f = np.fft.fftfreq(n)
    idx = np.arange(-r, r + 1)
    exact = np.exp(-2j * np.pi * np.outer(f, idx)) @ k @ np.exp(-2j * np.pi * np.outer(idx, f))
    assert np.allclose(H, exact, atol=1e-10)
    # and a large-kernel band metric runs
    a = np.random.default_rng(0).random((128, 128))
    assert not np.isnan(band_metrics(a * 0.9, a, make_psf("gaussian", 23.0))["band_rel_error"])


@pytest.mark.parametrize("name", list(CONFIGS))
def test_model_rf_is_exact(name):
    """Gradient of the center output must be zero outside the theoretical RF."""
    torch.manual_seed(0)
    m = build_model(name, width=8, dropout=0.0)
    g = erf_map(m, size=m.rf + 10, n_inputs=1)
    nz = np.argwhere(g > 0)
    span = nz.max(0) - nz.min(0) + 1
    assert span.max() <= m.rf


def test_conditions_reproducible():
    conds = build_conditions()
    c = next(c for c in conds if c["shape"] == "motion")
    assert np.array_equal(condition_kernel(c, 3), condition_kernel(c, 3))
    assert {c["group"] for c in conds} == {"sweep", "noise", "shape"}
