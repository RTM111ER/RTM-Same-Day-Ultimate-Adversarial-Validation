# Results Summary

## Exact reproduction
- Status: **PASS**
- Observed template score: **9/9**

## Exhaustive date scan
- Dates scanned: **73,414**
- Complete 9/9 matches: **1**
- Complete 9/9 date: **2026-07-14**
- Conditional prevalence in the scanned range: **1.36213801182e-05**

## Observed construction threshold
- Canonical arithmetic constructions: **37,792**
- Distinct targets: **5**
- Total family routes: **33**
- Total canonical hits: **36**

## Null-model aggregate results

| Model | Trials | 9/9 hits | Plus-one estimate | Construction >= observed |
|---|---:|---:|---:|---:|
| REAL_OBSERVER_RANDOM_DATE | 3,000,000 | 33 | 1.13333295556e-05 | 18,162 |
| RANDOM_OBSERVER_UNIFORM_HEBREW_FIXED_DATE | 3,000,000 | 0 | 3.33333222222e-07 | 72,393 |
| RANDOM_OBSERVER_NUMERIC_MATCHED_FIXED_DATE | 3,000,000 | 0 | 3.33333222222e-07 | 53,879 |
| JOINT_RANDOM_DATE_OBSERVER_UNIFORM_HEBREW | 3,000,000 | 0 | 3.33333222222e-07 | 7,620 |
| JOINT_RANDOM_DATE_OBSERVER_NUMERIC_MATCHED | 3,000,000 | 0 | 3.33333222222e-07 | 7,014 |

## Robustness
- Perturbation radius: **±500**
- Perturbations tested: **3,286**
- Perturbations retaining 9/9: **0**
- Maximum perturbation score: **8/9**

The five null models implement different distributions and should not be collapsed into one pooled p-value. Construction-density exceedance and exact locked 9/9 reproduction are also separate statistics.
