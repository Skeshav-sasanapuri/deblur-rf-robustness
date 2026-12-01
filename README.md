# When the Blur Is Bigger Than the Receptive Field

Final project for IMGS 789 (Advanced Robust ML for Interdisciplinary Imaging, RIT, Fall 2026).

**Question:** what happens to a CNN deblurring model when the blur is larger than
the part of the image the network can actually see (its receptive field)? Does
the quality drop sharply at that point, does the model start making up detail
(hallucination), and can Monte Carlo dropout uncertainty warn us when this happens?

## Setup at a glance

| Part | What we use |
|---|---|
| Data | DIV2K HR images, grayscale. 750 train / 50 val (from the train split); the 100 official validation images are the test set |
| Blur | Gaussian and motion PSFs, blur "extent" 1–81 px in training (95%-energy diameter, see `deblur/psf.py`) |
| Models | 4 small residual CNNs with controlled receptive field (RF): `rf21`, `rf41`, `rf81` (plain 3x3 convs) and `dil65` (dilated, same size as `rf21`) |
| Reference | Wiener deconvolution with the true PSF |
| Stress tests | blur extent up to 113 px (beyond training), noise up to 5x the training level, disk (defocus) blur never seen in training |
| Reliability | MC dropout uncertainty vs. error, selective prediction (reject the most uncertain images), error in the frequency band the blur removed |

Models currently (untrained ERF, measured with `scripts/model_summary.py`):

| model | layers | params | theoretical RF | effective RF (95%) |
|---|---|---|---|---|
| rf21  | 10 | 296,641   | 21 | 16.8 |
| rf41  | 20 | 665,921   | 41 | 25.1 |
| rf81  | 40 | 1,404,481 | 81 | 35.1 |
| dil65 | 10 | 296,641   | 65 | 60.7 |

(The ERF will be measured again after training, since training changes it.)

### Two design choices worth knowing

* **Models are trained on the whole blur range (1–81 px).** If they were only
  trained on small blurs, a failure on big blurs could just be "never saw this
  in training". Training on the full range means a failure inside that range is
  because of the receptive field. Blurs beyond 81 px are a separate stress test.
* **Only the image center is scored.** Pixels near the border of a blurred image
  depend on scene content outside the image, so no method can recover them. Each
  method gets a larger blurred image (384 px crop) and only the central
  128x128 is scored (`deblur/degrade.py: make_eval_pair`).

## Repository layout

```
deblur/
  psf.py              Gaussian / motion / disk PSFs, blur extent measure
  degrade.py          valid-convolution blur + noise, evaluation pairs
  wiener.py           Wiener deconvolution (with edge tapering)
  metrics.py          PSNR, SSIM, suppressed-frequency-band error
  models.py           CNNs with controlled RF, MC dropout prediction
  receptive_field.py  effective receptive field measurement (gradient based)
  data.py             DIV2K loading, random crops, random training kernels
  stress.py           the stress-test conditions (fully seeded)
  config.py           shared settings
scripts/
  download_div2k.py   download + unzip DIV2K into data/DIV2K
  prepare_data.py     convert DIV2K to grayscale .npy (fast loading)
  train.py            train one model (checkpoints/<model>/)
  evaluate.py         full stress-test suite incl. Wiener and MC dropout (results/)
  make_figures.py     all report figures (figures/) and summary tables
  run_all.py          train all models -> evaluate -> figures
  demo_degradations.py  sanity figure: PSFs, blurred images, Wiener results
  model_summary.py    params, RF and ERF of each model
tests/test_core.py    correctness checks (blur, FFT blur, alignment, PSF extent, RF, metrics)
docs/AI_USE.md        AI-use disclosure
```

## Setup

Python 3.10+ is needed.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/Mac: source .venv/bin/activate
# install PyTorch with CUDA first, using the command for your system from https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

Used for the results: Python 3.12, PyTorch 2.14.1 + CUDA 13.0
(`pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130`),
NVIDIA RTX 3050 Ti laptop GPU (4 GB), Windows 11.

## Data

```bash
python scripts/download_div2k.py              # ~3.9 GB total
python scripts/download_div2k.py --valid-only # ~0.4 GB, enough for the test set and demos
```

DIV2K: E. Agustsson and R. Timofte, "NTIRE 2017 Challenge on Single Image
Super-Resolution: Dataset and Study," CVPR Workshops, 2017. The images are not
included in this repository; check the dataset's terms of use on its website.
The stress-test set is not stored as images either. It is defined by code and
seeds (`deblur/stress.py`, `deblur/data.py: fixed_crops`), so anyone with DIV2K
can regenerate it exactly.

## Reproduce the results

```bash
python scripts/download_div2k.py
python scripts/prepare_data.py
python scripts/run_all.py          # trains 4 models (20k iterations each), evaluates, makes figures
```

On an RTX 3050 Ti laptop GPU (4 GB) training takes about 0.1-0.4 s per
iteration (batch 16, mixed precision), so roughly 6 hours for all four models.

## Quick checks

```bash
python -m pytest -q
python scripts/demo_degradations.py          # uses matplotlib's sample photo if no --image given
python scripts/model_summary.py
```

## Scope and limitations

* Grayscale images, spatially uniform (shift-invariant) blur, additive Gaussian noise.
  Real camera blur can vary across the image, and real noise is not Gaussian.
* The CNNs are blind (they are not given the PSF). Wiener gets the true PSF, so it
  is an upper reference for linear methods, not a fair competitor.
* Small models only (4 GB GPU). Conclusions are about how performance changes
  with blur size relative to receptive field, not about beating state-of-the-art models.

## AI use

See [docs/AI_USE.md](docs/AI_USE.md).
