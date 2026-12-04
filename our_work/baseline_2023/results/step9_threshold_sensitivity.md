# POST-HOC SENSITIVITY ANALYSIS - not part of the pre-registered step 9 result

Run `20261204-105151`. **This is a sensitivity table, not a result.** The pre-registered step 9 results and the headline (local_epochs = 5, primary model, pre-registered grid) are unchanged; nothing here may be used to choose a setting.

**What was varied:** only the decision-threshold grid. Old: 0.02-0.98 in steps of 0.01. Extended: 0.02-0.95 in steps of 0.01, then 0.951-0.999 in steps of 0.001. Thresholds are tuned on the VALIDATION set only (F1-maximising, smallest threshold on ties).

**Test-set note:** step 9 scored the test set once per run. To report test numbers at the new thresholds it had to be scored a **second time** (post-hoc). Both thresholds are scored in that one extra pass, so old-grid and extended-grid numbers come from the same predictions.

**Integrity:** the old-grid threshold recomputed here equals the logged step 9 threshold for 54 of 54 models, so the re-run is the same experiment. SHA-256 of the step 9 files at analysis time: `step9_eval.jsonl` 946147458be9ba38..., `step9_preregistration.md` fff0a3f12341a0d0... (unchanged).

## 1. Did the old grid limit the threshold?

| model | runs | old threshold at the grid edge (>= 0.97) | extended grid chose a different threshold | extended threshold above 0.98 | mean validation F1 old -> extended |
|---|---|---|---|---|---|
| primary | 27 | 13 | 17 | 13 | 0.6868 -> 0.6908 |
| secondary | 27 | 16 | 22 | 17 | 0.6510 -> 0.6611 |

## 2. HEADLINE setting (local_epochs 5), PRIMARY model: test metrics at the validation-tuned threshold, old grid vs extended grid

| clients | grid | threshold | F1 | precision | recall | recall Spoofing | recall Data Alteration | AUC |
|---|---|---|---|---|---|---|---|---|
| 15 | pre-registered grid (0.02-0.98) | 0.940 ± 0.035 | 0.667 ± 0.005 | 0.615 ± 0.047 | 0.734 ± 0.051 | 0.464 ± 0.093 | 0.990 ± 0.013 | 0.934 ± 0.005 |
| 15 | extended grid (to 0.999) | 0.997 ± 0.003 | 0.691 ± 0.025 | 0.708 ± 0.038 | 0.676 ± 0.042 | 0.350 ± 0.066 | 0.986 ± 0.021 | 0.934 ± 0.005 |
| 10 | pre-registered grid (0.02-0.98) | 0.977 ± 0.006 | 0.693 ± 0.009 | 0.684 ± 0.022 | 0.703 ± 0.005 | 0.399 ± 0.008 | 0.990 ± 0.016 | 0.935 ± 0.001 |
| 10 | extended grid (to 0.999) | 0.984 ± 0.014 | 0.693 ± 0.007 | 0.696 ± 0.018 | 0.689 ± 0.009 | 0.372 ± 0.033 | 0.990 ± 0.016 | 0.935 ± 0.001 |
| 5 | pre-registered grid (0.02-0.98) | 0.970 ± 0.017 | 0.702 ± 0.026 | 0.651 ± 0.039 | 0.763 ± 0.015 | 0.513 ± 0.031 | 1.000 ± 0.000 | 0.937 ± 0.013 |
| 5 | extended grid (to 0.999) | 0.980 ± 0.026 | 0.710 ± 0.026 | 0.675 ± 0.046 | 0.750 ± 0.004 | 0.486 ± 0.008 | 1.000 ± 0.000 | 0.937 ± 0.013 |
| all 9 runs | pre-registered grid (0.02-0.98) | 0.962 ± 0.026 | 0.687 ± 0.021 | 0.650 ± 0.044 | 0.733 ± 0.037 | 0.458 ± 0.070 | 0.994 ± 0.011 | 0.935 ± 0.007 |
| all 9 runs | extended grid (to 0.999) | 0.987 ± 0.017 | 0.698 ± 0.021 | 0.693 ± 0.034 | 0.705 ± 0.040 | 0.403 ± 0.073 | 0.992 ± 0.015 | 0.935 ± 0.007 |

## 3. local_epochs 5, SECONDARY model (final round): test metrics at the validation-tuned threshold, old grid vs extended grid

| clients | grid | threshold | F1 | precision | recall | recall Spoofing | recall Data Alteration | AUC |
|---|---|---|---|---|---|---|---|---|
| 15 | pre-registered grid (0.02-0.98) | 0.980 ± 0.000 | 0.646 ± 0.017 | 0.565 ± 0.041 | 0.757 ± 0.033 | 0.503 ± 0.068 | 0.998 ± 0.003 | 0.927 ± 0.005 |
| 15 | extended grid (to 0.999) | 0.994 ± 0.008 | 0.671 ± 0.003 | 0.619 ± 0.012 | 0.733 ± 0.022 | 0.454 ± 0.043 | 0.998 ± 0.003 | 0.927 ± 0.005 |
| 10 | pre-registered grid (0.02-0.98) | 0.980 ± 0.000 | 0.635 ± 0.013 | 0.533 ± 0.028 | 0.788 ± 0.023 | 0.568 ± 0.045 | 0.997 ± 0.003 | 0.925 ± 0.001 |
| 10 | extended grid (to 0.999) | 0.999 ± 0.000 | 0.661 ± 0.006 | 0.596 ± 0.011 | 0.742 ± 0.012 | 0.474 ± 0.024 | 0.995 ± 0.000 | 0.925 ± 0.001 |
| 5 | pre-registered grid (0.02-0.98) | 0.903 ± 0.116 | 0.659 ± 0.030 | 0.563 ± 0.038 | 0.796 ± 0.027 | 0.583 ± 0.052 | 0.998 ± 0.003 | 0.936 ± 0.011 |
| 5 | extended grid (to 0.999) | 0.919 ± 0.129 | 0.670 ± 0.020 | 0.587 ± 0.015 | 0.781 ± 0.029 | 0.551 ± 0.056 | 0.998 ± 0.003 | 0.936 ± 0.011 |
| all 9 runs | pre-registered grid (0.02-0.98) | 0.954 ± 0.069 | 0.647 ± 0.021 | 0.553 ± 0.035 | 0.780 ± 0.030 | 0.551 ± 0.061 | 0.998 ± 0.003 | 0.929 ± 0.008 |
| all 9 runs | extended grid (to 0.999) | 0.971 ± 0.075 | 0.667 ± 0.012 | 0.601 ± 0.018 | 0.752 ± 0.029 | 0.493 ± 0.058 | 0.997 ± 0.003 | 0.929 ± 0.008 |

## 4. All local-epochs settings, PRIMARY model, all 9 runs per row (test F1 at the tuned threshold)

| local epochs | old grid F1 | extended grid F1 | change (mean paired difference ± std) |
|---|---|---|---|
| 1 | 0.698 ± 0.017 | 0.698 ± 0.017 | +0.0000 ± 0.0000 |
| 3 | 0.692 ± 0.010 | 0.696 ± 0.015 | +0.0033 ± 0.0137 |
| 5 (headline) | 0.687 ± 0.021 | 0.698 ± 0.021 | +0.0105 ± 0.0179 |
