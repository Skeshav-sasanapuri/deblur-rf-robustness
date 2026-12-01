"""Measure the *effective* receptive field (ERF) of a model.

Following the idea of Luo et al. (NeurIPS 2016): take the gradient of the
center output pixel with respect to the input, average its magnitude over
random inputs, and see how far from the center most of the gradient mass is.
The ERF diameter here is the diameter of the centered disk holding `energy`
of the gradient mass (same definition as psf_extent, so the two are comparable).
"""
import torch

from .psf import psf_extent


def erf_map(model, size=None, n_inputs=16, device="cpu", seed=0):
    """Average |d out_center / d input| over random inputs. Returns 2D numpy.

    For residual models (output = input + correction) the identity path would
    put a gradient of exactly 1 on the center pixel and swamp the map, so the
    gradient of the *correction* (output - input) is used instead.
    """
    model = model.to(device).eval()
    if size is None:
        size = 2 * model.rf + 1
    g = torch.Generator(device="cpu").manual_seed(seed)
    acc = torch.zeros(size, size)
    for _ in range(n_inputs):
        x = torch.rand(1, 1, size, size, generator=g).to(device).requires_grad_(True)
        y = model(x)
        if getattr(model, "residual", False):
            y = y - x
        c = size // 2
        y[0, 0, c, c].backward()
        acc += x.grad[0, 0].abs().cpu()
    return (acc / n_inputs).numpy()


def erf_diameter(model, energy=0.95, **kw):
    m = erf_map(model, **kw)
    return psf_extent(m, energy=energy), m
