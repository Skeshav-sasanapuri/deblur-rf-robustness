# AI-use disclosure

This file is kept up to date during the project, as the course requires.

## Tool

Claude (Anthropic), used through Claude Code (desktop app).

## What it was used for so far

| Date | Task | What I did with the output |
|---|---|---|
| 2026-12-01 | Summarizing the course's project requirements from the course files | Checked against the original instruction files |
| 2026-12-01 | Checking a list of suggested references | It found that several references on the list could not be found or had wrong titles; I only kept papers that were confirmed on the publisher/proceedings pages |
| 2026-12-01 | Helping draft the project abstract | Edited the wording and the number of citations myself |
| 2026-12-01 | Writing the first version of the code in `deblur/`, `scripts/` and `tests/` | Reviewed the code and ran the tests (18 pass) and the demo script |
| 2026-12-01 | Drafting the 2-page literature review (sources checked against the papers) | Reviewed and edited |
| 2026-12-01 | Writing training, evaluation and figure scripts; choosing a colorblind-safe figure palette | Ran the tests (19 pass) and a short end-to-end run before the full experiments |

## How outputs were checked

* Citations: every reference was checked on the publisher, CVF, NeurIPS/PMLR or arXiv page before use.
* Code: unit tests in `tests/test_core.py` (blur is a true convolution, eval
  crops are aligned, PSF extent is correct, the theoretical receptive field
  matches the gradient footprint, metrics give expected values on known cases),
  plus visual checks with `scripts/demo_degradations.py`.
* Results: all numbers in the report will come from running the scripts in this repository.

## To fill in before submission

* Any further AI use (training/evaluation code, report writing, slides).
* Which AI suggestions I rejected or changed, and why.
