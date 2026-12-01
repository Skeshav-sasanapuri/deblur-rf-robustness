"""Shared experiment settings (one place, so train/eval stay consistent)."""

PATCH = 128            # size of the blurred/sharp patches the models see
MARGIN = 80            # extra context on each side for the valid blur -> max kernel 161
                       # (largest test kernel: Gaussian with extent 113 px, ~139 px wide)
CROP = PATCH + 2 * MARGIN

# Evaluation: every method gets a larger blurred image and only the central
# PATCH x PATCH region is scored. EVAL_CONTEXT extra pixels per side means even
# for the largest test kernel the scored pixels have > RF/2 of real blurred
# context around them, so no method is judged on pixels whose information was
# cut off by the image border.
EVAL_CONTEXT = 48
EVAL_CROP = PATCH + 2 * (MARGIN + EVAL_CONTEXT)   # 384

# Training distribution (in-distribution). Blur extents are in pixels
# (95%-energy diameter, see psf.psf_extent).
TRAIN_SHAPES = ["gaussian", "motion"]
TRAIN_EXTENT = (1.0, 81.0)       # covers the RF of every model, so RF is the limit, not training range
TRAIN_NOISE = (0.0, 0.01)        # noise std on [0, 1] images

# Data split (DIV2K): 800 train HR images -> first 750 train, last 50 validation.
# The 100 official DIV2K validation images are used only as the test set.
N_TRAIN_IMAGES = 750

SEED = 0
