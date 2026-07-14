# Run Commands

## Exact reported run

```bash
python3 src/RTM_SAME_DAY_ULTIMATE_ADVERSARIAL.py \
  --date-start 1900-01-01 \
  --date-end 2100-12-31 \
  --trials 1000000 \
  --replicates 3 \
  --batch-size 4096 \
  --max-terms 4 \
  --device cuda \
  --perturb-radius 500 \
  --outdir ultimate_results_gpu
```

## Smoke test

```bash
python3 src/RTM_SAME_DAY_ULTIMATE_ADVERSARIAL.py \
  --date-start 1900-01-01 \
  --date-end 2100-12-31 \
  --trials 10000 \
  --replicates 1 \
  --batch-size 512 \
  --max-terms 4 \
  --device auto \
  --perturb-radius 500 \
  --outdir smoke_results
```

GPU acceleration affects runtime only; it does not change the logical definition of the tests.
