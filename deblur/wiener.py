"""Wiener deconvolution with the true (known) PSF.

This is the physics-based reference. It has global support (it works in the
Fourier domain over the whole image), so unlike a CNN it is not limited by a
receptive field. It does need the PSF, which the CNNs are not given.
"""
import numpy as np


def psf_to_otf(k, shape):
    """Optical transfer function of kernel k on an image grid of `shape`."""
    h, w = shape
    pad = np.zeros((h, w), dtype=np.float64)
    kh, kw = k.shape
    pad[:kh, :kw] = k
    # move kernel center to (0, 0) so the OTF has no phase shift
    pad = np.roll(pad, (-(kh // 2), -(kw // 2)), axis=(0, 1))
    return np.fft.fft2(pad)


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
    H = psf_to_otf(k, x.shape)
    x_circ = np.real(np.fft.ifft2(np.fft.fft2(x) * H))
    w = _taper_window(x.shape, p)
    x = w * x + (1 - w) * x_circ
    G = np.conj(H) / (np.abs(H) ** 2 + nsr)
    out = np.real(np.fft.ifft2(np.fft.fft2(x) * G))
    return out[p:-p, p:-p].astype(np.float32)


def _taper_window(shape, p):
    """1 inside the original image, raised-cosine ramp to 0 across the p-pixel padding."""
    def ramp(n):
        d = np.minimum(np.arange(n), np.arange(n)[::-1]).astype(np.float64)  # distance to edge
        return np.clip(0.5 - 0.5 * np.cos(np.pi * np.clip(d / p, 0, 1)), 0, 1)
    return np.outer(ramp(shape[0]), ramp(shape[1]))
