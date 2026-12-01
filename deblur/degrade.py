"""Forward model: blurred = sharp * psf + noise.

To avoid fake boundary effects (zero / reflect / circular padding), the blur
is applied as a *valid* convolution on a larger crop and then the center is
kept. So every pixel of the blurred patch was formed from real image content,
like in a real camera.
"""
import numpy as np
import torch
import torch.nn.functional as F

from .psf import pad_to


def blur_valid(big, kernels):
    """Blur a batch of large crops with one kernel per image (valid conv).

    big     : tensor [B, 1, H, W]
    kernels : list of B numpy kernels (odd sizes, can differ)
    returns : tensor [B, 1, H-K+1, W-K+1], K = largest kernel size in the list
    """
    b = big.shape[0]
    if len(kernels) != b:
        raise ValueError("need one kernel per image")
    ksize = max(k.shape[0] for k in kernels)
    ks = np.stack([pad_to(k, ksize) for k in kernels])[:, None]  # [B,1,K,K]
    # conv2d is cross-correlation, so flip to get a true convolution
    ks = torch.from_numpy(ks[..., ::-1, ::-1].copy()).to(big)
    # grouped conv: every image gets its own kernel
    out = F.conv2d(big.reshape(1, b, *big.shape[-2:]), ks, groups=b)
    return out.reshape(b, 1, *out.shape[-2:])


def blur_valid_fft(big, kernels):
    """Same result as blur_valid, computed with FFTs (much faster for big kernels).

    Circular convolution of an N x N image with a centered K x K kernel equals
    the linear convolution everywhere the kernel does not wrap around, i.e. on
    the central (N-K+1) x (N-K+1) region, which is exactly the valid output.
    """
    b, _, h, w = big.shape
    ksize = max(k.shape[0] for k in kernels)
    r = ksize // 2
    pad = np.zeros((b, h, w), dtype=np.float32)
    for i, k in enumerate(kernels):
        kp = pad_to(k, ksize)
        pad[i, :ksize, :ksize] = kp
    # move each kernel's center to (0, 0)
    pad = np.roll(pad, (-r, -r), axis=(1, 2))
    kf = torch.fft.rfft2(torch.from_numpy(pad).to(big.device))
    out = torch.fft.irfft2(torch.fft.rfft2(big[:, 0].float()) * kf, s=(h, w))
    return out[:, None, r:h - r, r:w - r].to(big.dtype)


def center_crop(x, size):
    h, w = x.shape[-2:]
    t, l = (h - size) // 2, (w - size) // 2
    return x[..., t:t + size, l:l + size]


def degrade(big, kernels, patch, noise_sigma=0.0, generator=None):
    """Make (blurred, sharp) pairs of size `patch` from larger crops.

    big must be at least patch + (largest kernel size - 1) on each side.
    noise_sigma : std of additive Gaussian noise (images are in [0, 1]);
                  a float, or a list/tensor with one value per image.
    """
    blurred = center_crop(blur_valid_fft(big, kernels), patch)
    sharp = center_crop(big, patch)
    sig = torch.as_tensor(noise_sigma, dtype=big.dtype, device=big.device)
    if sig.ndim == 1:
        sig = sig.view(-1, 1, 1, 1)
    if torch.any(sig > 0):
        if generator is None:
            noise = torch.randn_like(blurred)
        else:
            noise = torch.randn(blurred.shape, generator=generator,
                                device=generator.device).to(blurred)
        blurred = blurred + sig * noise
    return blurred, sharp


def make_eval_pair(big, kernel, noise_sigma=0.0, generator=None, patch=None):
    """Evaluation pair for ONE image.

    big : tensor [1, 1, N, N] sharp crop (N = config.EVAL_CROP)
    returns (blurred_full, sharp_center):
      blurred_full : the whole valid-blurred image [1, 1, N-K+1, N-K+1]
                     -> give this to the method
      sharp_center : the central `patch` x `patch` of the sharp crop
                     -> compare with center_crop(method_output, patch)
    N-K+1-patch is even for odd K and even N, so the centers line up exactly.
    """
    from . import config
    patch = config.PATCH if patch is None else patch
    blurred = blur_valid_fft(big, [kernel])
    if noise_sigma > 0:
        if generator is None:
            noise = torch.randn_like(blurred)
        else:
            noise = torch.randn(blurred.shape, generator=generator,
                                device=generator.device).to(blurred)
        blurred = blurred + noise_sigma * noise
    if blurred.shape[-1] < patch:
        raise ValueError("kernel too large for this crop size")
    return blurred, center_crop(big, patch)
