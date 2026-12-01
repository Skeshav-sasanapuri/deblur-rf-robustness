"""Wiener deconvolution with the true (known) PSF.

This is the physics-based reference. It has global support (it works in the
Fourier domain over the whole image), so unlike a CNN it is not limited by a
receptive field. It does need the PSF, which the CNNs are not given.
"""
import numpy as np


def psf_to_otf(k, shape):
    """Optical transfer function of kernel k on an image grid of `shape`."""
    return np.fft.fft2(_wrap_centered(k, shape))


def _wrap_centered(k, shape):
    """Place kernel k with its center at (0, 0) on an h x w grid. Entries are
    wrapped (added modulo the grid size), so this also works when the kernel is
    larger than the grid: the DFT then equals the kernel's exact frequency
    response sampled at the grid frequencies."""
    h, w = shape
    kh, kw = k.shape
    yy = (np.arange(kh) - kh // 2) % h
    xx = (np.arange(kw) - kw // 2) % w
    pad = np.zeros((h, w), dtype=np.float64)
    np.add.at(pad, (yy[:, None], xx[None, :]), k)
    return pad


def wiener_deconv(blurred, k, nsr=1e-3):
    """Restore one 2D image.

    blurred : 2D array in [0, 1]
    k       : PSF
    nsr     : noise-to-signal power ratio (regularization). For noise std s
              on [0,1] images, something around s**2 / 0.05 is a reasonable start;
              scripts tune it on validation data.
    To reduce ringing from the image borders, the image is reflect-padded by
    the kernel size and the padding is "edge tapered": it is blended toward a
    circularly blurred copy, so the padded image better fits the circular
    convolution model the FFT assumes. Pixels near the border still depend on
    content outside the image, so evaluation should use the image center
    (see degrade.make_eval_pair).
    """
    blurred = np.asarray(blurred, dtype=np.float64)
    p = k.shape[0]
    x = np.pad(blurred, p, mode="reflect")
    s = x.shape
    H = _psf_to_rotf(k, s)  # real-input FFTs: same result as fft2, about 2x faster
    x_circ = np.fft.irfft2(np.fft.rfft2(x) * H, s=s)
    w = _taper_window(s, p)
    x = w * x + (1 - w) * x_circ
    G = np.conj(H) / (np.abs(H) ** 2 + nsr)
    out = np.fft.irfft2(np.fft.rfft2(x) * G, s=s)
    return out[p:-p, p:-p].astype(np.float32)


def _psf_to_rotf(k, shape):
    return np.fft.rfft2(_wrap_centered(k, shape))


def _taper_window(shape, p):
    """1 inside the original image, raised-cosine ramp to 0 across the p-pixel padding."""
    def ramp(n):
        d = np.minimum(np.arange(n), np.arange(n)[::-1]).astype(np.float64)  # distance to edge
        return np.clip(0.5 - 0.5 * np.cos(np.pi * np.clip(d / p, 0, 1)), 0, 1)
    return np.outer(ramp(shape[0]), ramp(shape[1]))
