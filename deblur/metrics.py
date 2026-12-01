"""Image quality and hallucination metrics.

All functions take single 2D numpy images in [0, 1] (or torch tensors that are
converted), so results are easy to check by hand.
"""
import numpy as np

from .wiener import psf_to_otf


def _np(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64).squeeze()


def psnr(pred, target, data_range=1.0):
    pred, target = _np(pred), _np(target)
    mse = np.mean((pred - target) ** 2)
    if mse == 0:
        return float("inf")
    return float(10 * np.log10(data_range ** 2 / mse))


def _gauss_window(size=11, sigma=1.5):
    ax = np.arange(size) - size // 2
    g = np.exp(-ax ** 2 / (2 * sigma ** 2))
    g /= g.sum()
    return np.outer(g, g)


def _filter_valid(img, win):
    # valid 2D filtering via FFT-free sliding window sums (small window, fine)
    from numpy.lib.stride_tricks import sliding_window_view
    v = sliding_window_view(img, win.shape)
    return np.einsum("ijkl,kl->ij", v, win)


def ssim(pred, target, data_range=1.0):
    """Standard SSIM (Wang et al. 2004): 11x11 Gaussian window, sigma 1.5."""
    x, y = _np(pred), _np(target)
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    w = _gauss_window()
    mx, my = _filter_valid(x, w), _filter_valid(y, w)
    sxx = _filter_valid(x * x, w) - mx ** 2
    syy = _filter_valid(y * y, w) - my ** 2
    sxy = _filter_valid(x * y, w) - mx * my
    s = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (sxx + syy + c2))
    return float(s.mean())


def suppressed_band_mask(k, shape, threshold=0.05):
    """Frequencies where the blur keeps less than `threshold` of the signal
    amplitude (|OTF| < threshold). Content there is mostly *not* in the
    blurred image, so whatever the network puts there comes from its prior."""
    return np.abs(psf_to_otf(k, shape)) < threshold


def band_metrics(pred, target, k, threshold=0.05):
    """Error and energy in the frequencies the blur removed.

    returns dict with
      band_frac      : fraction of frequencies in the suppressed band
      band_rel_error : ||M (F pred - F target)||^2 / ||M F target||^2
                       (0 = perfect recovery, ~1 = no better than predicting zero there)
      band_energy_ratio : ||M F pred||^2 / ||M F target||^2
                       (<1 missing detail / over-smoothed, >1 extra detail;
                        a high ratio together with high error suggests hallucination)
    NaN values are returned when the band is empty (very small blur).
    """
    pred, target = _np(pred), _np(target)
    m = suppressed_band_mask(k, target.shape, threshold)
    # remove the mean so the DC term does not dominate
    fp = np.fft.fft2(pred - pred.mean())
    ft = np.fft.fft2(target - target.mean())
    et = np.sum(np.abs(ft[m]) ** 2)
    if m.sum() == 0 or et == 0:
        return {"band_frac": float(m.mean()), "band_rel_error": float("nan"),
                "band_energy_ratio": float("nan")}
    return {
        "band_frac": float(m.mean()),
        "band_rel_error": float(np.sum(np.abs(fp[m] - ft[m]) ** 2) / et),
        "band_energy_ratio": float(np.sum(np.abs(fp[m]) ** 2) / et),
    }
