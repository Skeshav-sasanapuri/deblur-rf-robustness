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
| Models | 4 small residual CNNs with controlled receptive field (RF): `rf21`, `rf41`, `rf81` (standard 3x3 convs in residual blocks) and `dil65` (dilated, same size as `rf21`) |
| Reference | Wiener deconvolution with the true PSF |
| Stress tests | blur extent up to 113 px (beyond training), noise up to 5x the training level, disk (defocus) blur never seen in training |
| Reliability | MC dropout uncertainty vs. error, selective prediction (reject the most uncertain images), error in the frequency band the blur removed |

Each model is: 3x3 conv -> residual blocks (conv, ReLU, Dropout2d, conv, skip,
scaled by 0.1) -> 3x3 conv, and its output is added to the blurred input.

| model | layers | params | theoretical RF | ERF at init | ERF trained | best val PSNR |
|---|---|---|---|---|---|---|
| rf21  | 10 | 296,641   | 21 | 6.2  | 9.2  | 25.06 dB |
| rf41  | 20 | 665,921   | 41 | 6.6  | 9.3  | 25.16 dB |
| rf81  | 40 | 1,404,481 | 81 | 6.5  | 9.6  | 25.33 dB |
| dil65 | 10 | 296,641   | 65 | 25.1 | 33.5 | 25.13 dB |

(ERF = diameter holding 95% of the input-gradient mass of the center output
pixel. The blurred validation input scores 24.59 dB.)

**Note on the architecture.** The first version used a plain conv/ReLU stack
without skip connections. The 20-layer model (rf41) collapsed during training:
its last hidden layer died and it returned the blurred input unchanged for all
20k iterations. Adding skip connections around pairs of convs fixed this, and all
four models were retrained with the same design so they stay comparable.

## Main results

All numbers are in `results/summary_table.csv` and `results/hypotheses.json`;
figures are in `figures/`.

* Depth hardly changes the trained ERF (9.2 -> 9.6 px for RF 21 -> 81); dilation does (33.5 px).
* The gain over the blurred input fades gradually with blur size (no sharp drop
  at the ERF); the knee is at 1.4-5x the ERF. H1 holds in 2 of 6 cases.
* Dilation keeps 1 dB gain to a larger Gaussian blur (17 vs 9 px) but not motion blur (H2 partly).
* The CNNs over-smooth rather than hallucinate (they put ~20% of the true energy
  into the frequencies the blur removed).
* MC-dropout uncertainty is *lower* for the largest blurs, so it does not flag the
  failures: Spearman(uncertainty, error) <= 0.36, selective prediction at 80%
  coverage gains at most 0.14 dB (H3 not supported).
* At 5x the training noise every CNN is slightly worse than its input.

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

On an RTX 3050 Ti laptop GPU (4 GB), training took 40 min (rf21), 40 min
(dil65), 80 min (rf41) and 145 min (rf81), about 5.1 hours in total (batch 16,
mixed precision), and the evaluation took about 1.3 hours. If a run is
interrupted, running `run_all.py` again skips finished models and resumes the
current one from its last checkpoint (`checkpoints/<model>/resume.pt`, saved every
1000 iterations).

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
* Small models only (4 GB GPU), one seed each, 20k iterations. Conclusions are about how performance changes
  with blur size relative to receptive field, not about beating state-of-the-art models.

## AI use

See [docs/AI_USE.md](docs/AI_USE.md).
