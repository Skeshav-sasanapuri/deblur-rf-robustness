"""Image loading, random training crops, and random training kernels."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from . import config
from .psf import make_psf, psf_extent

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".npy"}


def list_images(folder):
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMG_EXT)
    if not files:
        raise FileNotFoundError(f"no images found in {folder}")
    return files


@lru_cache(maxsize=None)
def load_gray_u8(path):
    """Grayscale uint8 image. .npy files (made by scripts/prepare_data.py) are
    memory-mapped, which is much faster than decoding a 2K PNG for every crop."""
    path = Path(path)
    if path.suffix == ".npy":
        return np.load(path, mmap_mode="r")
    return np.asarray(Image.open(path).convert("L"), dtype=np.uint8)


def gray_to_npy(src_folder, dst_folder):
    """Convert every image in src_folder to a grayscale uint8 .npy file."""
    dst = Path(dst_folder)
    dst.mkdir(parents=True, exist_ok=True)
    for f in list_images(src_folder):
        out = dst / (f.stem + ".npy")
        if not out.exists():
            np.save(out, np.asarray(Image.open(f).convert("L"), dtype=np.uint8))
    return sorted(dst.glob("*.npy"))


def split_files(root="data/DIV2K_gray"):
    """train / val / test file lists (see config.N_TRAIN_IMAGES)."""
    root = Path(root)
    tr = sorted((root / "train").glob("*.npy"))
    te = sorted((root / "valid").glob("*.npy"))
    if not tr or not te:
        raise FileNotFoundError(f"run scripts/prepare_data.py first (looked in {root})")
    return tr[:config.N_TRAIN_IMAGES], tr[config.N_TRAIN_IMAGES:], te


def to_float(img_u8):
    return img_u8.astype(np.float32) / 255.0


# ---------------------------------------------------------------- kernels

def param_for_extent(shape, extent, angle_deg=0.0, tol=0.05):
    """Find the size parameter (sigma / length / radius) that gives a PSF with
    the requested 95%-energy extent, by bisection. For motion blur the result
    depends slightly on the angle (pixel grid), so pass the angle you will use."""
    if extent <= 1.0:
        return 0.0
    lo, hi = 0.0, 2.0 * extent
    for _ in range(40):
        mid = (lo + hi) / 2
        e = psf_extent(make_psf(shape, mid, angle_deg))
        if abs(e - extent) < tol:
            return mid
        if e < extent:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


class KernelSampler:
    """Random training kernels: shape from `shapes`, extent log-uniform in `extent_range`."""

    def __init__(self, shapes=config.TRAIN_SHAPES, extent_range=config.TRAIN_EXTENT, seed=0):
        self.shapes = list(shapes)
        self.lo, self.hi = extent_range
        self.rng = np.random.default_rng(seed)
        self._cache = {}

    def _param(self, shape, extent):
        # inverted at angle 0 and on a 0.5 px grid for speed; the real extent
        # can differ slightly, so sample() reports the measured extent
        key = (shape, round(extent * 2) / 2)
        if key not in self._cache:
            self._cache[key] = param_for_extent(shape, key[1])
        return self._cache[key]

    def sample(self):
        shape = self.shapes[self.rng.integers(len(self.shapes))]
        # log-uniform: every scale (1-3 px, 3-9 px, 9-27 px, ...) is drawn equally often,
        # so the many hopeless huge blurs do not swamp the gradient of the small ones
        extent = float(np.exp(self.rng.uniform(np.log(self.lo), np.log(self.hi))))
        angle = float(self.rng.uniform(0, 180))
        k = make_psf(shape, self._param(shape, extent), angle)
        return k, {"shape": shape, "extent": psf_extent(k), "angle": angle}


# ---------------------------------------------------------------- datasets

class RandomCrops(Dataset):
    """Random sharp crops of size config.CROP with flip/rot90 augmentation.
    Blur is applied later on the GPU (see degrade.py), so kernels can change
    every batch."""

    def __init__(self, files, n_per_epoch=8000, crop=config.CROP, seed=0, augment=True):
        self.files = list(files)
        self.n = n_per_epoch
        self.crop = crop
        self.seed = seed
        self.epoch = 0
        self.augment = augment

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        rng = np.random.default_rng((self.seed, self.epoch, idx))
        img = load_gray_u8(self.files[rng.integers(len(self.files))])
        h, w = img.shape
        t = rng.integers(0, h - self.crop + 1)
        l = rng.integers(0, w - self.crop + 1)
        x = img[t:t + self.crop, l:l + self.crop]
        if self.augment:
            x = np.rot90(x, rng.integers(4))
            if rng.random() < 0.5:
                x = x[:, ::-1]
        return torch.from_numpy(to_float(np.ascontiguousarray(x)))[None]


def fixed_crops(files, crop=config.EVAL_CROP, per_image=1, seed=config.SEED):
    """Deterministic crops for validation/test. Returns float tensor [N,1,crop,crop]
    and a list of (file name, top, left) so the exact crops can be reported."""
    rng = np.random.default_rng(seed)
    out, meta = [], []
    for f in files:
        img = load_gray_u8(f)
        h, w = img.shape
        for _ in range(per_image):
            t = int(rng.integers(0, h - crop + 1))
            l = int(rng.integers(0, w - crop + 1))
            out.append(to_float(img[t:t + crop, l:l + crop]))
            meta.append((Path(f).name, t, l))
    return torch.from_numpy(np.stack(out))[:, None], meta
