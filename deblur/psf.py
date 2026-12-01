"""Point spread functions (blur kernels).

All kernels are 2D float32 numpy arrays with odd side length, centered, and
normalized to sum to 1.

Three shapes are used in the project:
  - gaussian : smooth blur (e.g. defocus/optics approximated as Gaussian)
  - motion   : straight-line camera motion of a given length and angle
  - disk     : uniform out-of-focus blur (used as a "shape shift" at test time)
"""
import math

import numpy as np


def _odd(n):
    n = int(math.ceil(n))
    return n if n % 2 == 1 else n + 1


def gaussian_psf(sigma, size=None):
    """Isotropic Gaussian PSF. Default size covers +-3 sigma."""
    if sigma <= 0:
        return delta_psf()
    size = _odd(6 * sigma + 1) if size is None else _odd(size)
    r = size // 2
    y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float64)
    k = np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2))
    return (k / k.sum()).astype(np.float32)


def motion_psf(length, angle_deg=0.0, size=None, oversample=10):
    """Linear motion blur of `length` pixels at `angle_deg`.

    The line is drawn with many sub-pixel samples and bilinear splatting,
    so non-integer lengths and arbitrary angles give smooth kernels.
    """
    if length <= 1:
        return delta_psf()
    size = _odd(length + 2) if size is None else _odd(size)
    r = size // 2
    k = np.zeros((size, size), dtype=np.float64)
    theta = math.radians(angle_deg)
    n = max(2, int(length * oversample))
    ts = np.linspace(-(length - 1) / 2, (length - 1) / 2, n)
    xs = r + ts * math.cos(theta)
    ys = r - ts * math.sin(theta)  # image y axis points down
    x0 = np.floor(xs).astype(int)
    y0 = np.floor(ys).astype(int)
    fx = xs - x0
    fy = ys - y0
    for dx, dy, w in [(0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
                      (0, 1, (1 - fx) * fy), (1, 1, fx * fy)]:
        xi, yi = x0 + dx, y0 + dy
        ok = (xi >= 0) & (xi < size) & (yi >= 0) & (yi < size)
        np.add.at(k, (yi[ok], xi[ok]), w[ok])
    return (k / k.sum()).astype(np.float32)


def disk_psf(radius, size=None, oversample=8):
    """Uniform disk (pillbox) PSF with anti-aliased edge."""
    if radius <= 0.5:
        return delta_psf()
    size = _odd(2 * radius + 3) if size is None else _odd(size)
    r = size // 2
    s = oversample
    # sample each pixel on an s x s sub-grid to get partial coverage at the edge
    off = (np.arange(s) + 0.5) / s - 0.5
    y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float64)
    k = np.zeros_like(x)
    for oy in off:
        for ox in off:
            k += ((x + ox) ** 2 + (y + oy) ** 2) <= radius ** 2
    return (k / k.sum()).astype(np.float32)


def delta_psf():
    return np.ones((1, 1), dtype=np.float32)


def psf_extent(k, energy=0.95):
    """Diameter (in pixels) of the smallest centered disk that holds `energy`
    of the kernel mass. Used as one common "blur size" number for all shapes,
    so it can be compared with the network's receptive field.
    """
    k = np.asarray(k, dtype=np.float64)
    k = k / k.sum()
    h, w = k.shape
    y, x = np.mgrid[0:h, 0:w]
    cy, cx = (k * y).sum(), (k * x).sum()
    keep = k.ravel() > 0
    r = np.sqrt((y - cy) ** 2 + (x - cx) ** 2).ravel()[keep]
    m = k.ravel()[keep]
    # Each pixel's mass is spread evenly over [r - 0.5, r + 0.5] (one pixel
    # width), so the enclosed mass F(R) is continuous in R and the extent
    # changes smoothly with kernel size and angle. Solve F(R) = energy.
    lo, hi = 0.0, float(r.max()) + 0.5
    for _ in range(60):
        mid = (lo + hi) / 2
        if np.sum(m * np.clip(mid - (r - 0.5), 0.0, 1.0)) < energy:
            lo = mid
        else:
            hi = mid
    # a single-pixel kernel gives 2 * 0.45 = 0.9 (about one pixel)
    return float(lo + hi)


def make_psf(shape, size_param, angle_deg=0.0):
    """Build a PSF from a shape name and its main size parameter.

    gaussian -> size_param is sigma
    motion   -> size_param is length in pixels
    disk     -> size_param is radius in pixels
    """
    if shape == "gaussian":
        return gaussian_psf(size_param)
    if shape == "motion":
        return motion_psf(size_param, angle_deg)
    if shape == "disk":
        return disk_psf(size_param)
    raise ValueError(f"unknown PSF shape: {shape}")


def pad_to(k, size):
    """Zero-pad a centered kernel to an odd `size` x `size` array."""
    size = _odd(size)
    h, w = k.shape
    if h > size or w > size:
        raise ValueError(f"kernel {k.shape} larger than {size}")
    out = np.zeros((size, size), dtype=k.dtype)
    t, l = (size - h) // 2, (size - w) // 2
    out[t:t + h, l:l + w] = k
    return out
