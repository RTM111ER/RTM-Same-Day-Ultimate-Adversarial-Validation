# RTM Same-Day Ultimate Adversarial Validation

This repository contains the exact analysis code and complete machine-readable output set used for the adversarial validation of the RTM same-day observer-linked convergence documented for **14 July 2026**.

**Associated research record:** DOI **10.5281/zenodo.21363194**

## Contents

- `src/RTM_SAME_DAY_ULTIMATE_ADVERSARIAL.py` — exact analysis script used for the reported run.
- `results/` — complete output set from the reported GPU run.
- `docs/RESULTS_SUMMARY.md` — concise result summary.
- `docs/RUN_COMMAND.md` — exact reported command and a smoke-test command.
- `docs/REPRODUCIBILITY.md` — seeds, environment, hashes, and interpretation limits.
- `requirements.txt` — core Python dependencies.
- `CHECKSUMS_SHA256.txt` — SHA-256 checksums for repository files.

## Validation scope

The suite performs:

1. Exact reproduction audit of the locked observed structure.
2. Exhaustive Gregorian date scan from 1900-01-01 through 2100-12-31.
3. Canonical construction-space search with algebraic rearrangements collapsed by coefficient vectors.
4. Random-date null model with the real observer fixed.
5. Two random-observer null models on the observed date.
6. Two joint random date-observer null models.
7. Local perturbation analysis.
8. Source-family ablation.
9. Phrase-variant sensitivity analysis.

The reported run contains **15,000,000 randomized null trials across five distinct null models**, with **3,000,000 trials per model**. The five models are reported separately and are not pooled into a single universal probability.

## Headline results

- Exact reproduction audit: **PASS**
- Observed structural template score: **9/9**
- Exhaustive date scan: **73,414 dates**
- Complete 9/9 dates found: **1**
- Unique complete 9/9 date: **2026-07-14**
- Canonical arithmetic constructions evaluated: **37,792**
- Local perturbations tested: **3,286**
- Perturbations preserving 9/9: **0**
- Phrase sensitivity: only the locked original formulation retained **9/9**

### Randomized null models

Each model below contains 3,000,000 trials.

| Null model | Complete 9/9 hits |
|---|---:|
| Real observer + random date | 33 |
| Random observer, uniform Hebrew-letter model, fixed observed date | 0 |
| Random observer, broad numeric-anchor model, fixed observed date | 0 |
| Joint random date + observer, uniform Hebrew-letter model | 0 |
| Joint random date + observer, broad numeric-anchor model | 0 |

For a zero-hit 3,000,000-trial model, the plus-one Monte Carlo estimate is approximately **3.33 × 10^-7 within that specific null model**. It is not presented as a universal post-selection-adjusted probability.

## Interpretation limit

The repository does not claim that all displayed arithmetic closures are statistically independent, and it does not reconstruct unlogged historical formulas or phrasings that may have been tried before discovery. Results are conditional on the explicit protocols and null models implemented in the code.

The strongest reproducible conclusion is that the complete locked 9/9 structure is highly atypical under the explicit date, observer, and joint date-observer null models tested here.

## License

No software license is imposed by this package. The repository owner should choose an explicit code license when publishing the GitHub repository.
