# AI-use disclosure

This file is kept up to date during the project, as the course requires.

## Tool

Claude (Anthropic), used through Claude Code (desktop app).

## What it was used for

| Date | Task | What I did with the output |
|---|---|---|
| 2026-12-01 | Summarizing the course's project requirements from the course files | Checked against the original instruction files |
| 2026-12-01 | Checking a list of suggested references | It found that several references on the list could not be found or had wrong titles; I only kept papers that were confirmed on the publisher/proceedings pages |
| 2026-12-01 | Helping draft the project abstract | Edited the wording and the number of citations myself |
| 2026-12-01 | Writing the first version of the code in `deblur/`, `scripts/` and `tests/` | Reviewed the code and ran the tests (18 pass) and the demo script |
| 2026-12-01 | Drafting the 2-page literature review (sources checked against the papers) | Reviewed and edited |
| 2026-12-01 | Writing training, evaluation and figure scripts; choosing a colorblind-safe figure palette | Ran the tests (19 pass) and a short end-to-end run before the full experiments |
| 2026-12-01 | Adding resume-from-checkpoint to training after the laptop shut down mid-run | Tested by resuming a run; the test suite has 20 tests and all pass |
| 2026-12-01/02 | Diagnosing why rf41 did not learn (dead last layer) and switching all models to residual blocks | Checked short test runs and the validation curves before retraining all four models |
| 2026-12-02 | Analysis of the results, figure fixes (paired confidence intervals for gains, PSNR cap for a saturated test crop) and drafting the results/discussion text of the report | Checked every number in the report against `results/` and the CSV files, and edited the text |

## How outputs were checked

* Citations: every reference was checked on the publisher, CVF, NeurIPS/PMLR or arXiv page before use.
* Code: unit tests in `tests/test_core.py` (blur is a true convolution, eval
  crops are aligned, PSF extent is correct, the theoretical receptive field
  matches the gradient footprint, metrics give expected values on known cases),
  plus visual checks with `scripts/demo_degradations.py`.
* Results: all numbers in the report come from running the scripts in this repository
  (`results/summary_table.csv`, `results/hypotheses.json`, `results/per_image.csv`).

## Suggestions that were rejected or changed

* The first abstract and literature review drafts had too many citations (13) and
  sounded too polished; I cut them to 6 and 7 references and rewrote them in my own voice.
* Several references from an initial reading list could not be verified, so they were not used.
* The first, plain CNN design did not train at 20+ layers; it was replaced by
  residual blocks and all models were retrained (the failed runs are described in the report).
* A proposed GPU temperature pause in the training loop was not kept; the
  resume-from-checkpoint logic was enough.
