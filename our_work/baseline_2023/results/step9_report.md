# Step 9 - evaluation of the federated 2023 DNN (FedAvg + server Adam, no DP)

Run `20261204-101414`. Mean ± sample std over seeds 0-2.

## 1. Decisions fixed before any test set was scored

Written 2026-12-04T10:19:29 (run `20261204-101414`). At this moment no honest test set has been scored; every number below is a validation number.

1. **Honest, PRIMARY result = the best-validation-AUC round**: for each run, the round (1-100) whose model has the highest validation AUC (first such round on ties). Selected on validation only. **SECONDARY = the final-round (round 100) model.** Both are scored on the test set.
2. **as_published** = the final-round model at threshold 0.5 on the pooled per-client validation slices, as the authors report. It never touches the test set.
3. **Threshold**: for each honest model, the F1-maximising threshold on the VALIDATION set (grid 0.02-0.98, step 0.01). Results are shown at 0.5 and at that threshold.
4. **Local epochs**: honest is trained with [1, 3, 5] local epochs per round. **Rule**: the HEADLINE setting is the one with the highest mean validation AUC of the primary model over the 9 runs (15/10/5 clients x seeds 0-2); ties go to fewer local epochs. `local_epochs = 1` is what the authors used and is always reported as the REFERENCE.
5. Each run's test set is scored **exactly once** (one-shot guard; both checkpoints in that single call). Settings that are not the headline are still scored once per run but are reported as non-headline.

## Validation AUC by local epochs (the only evidence used for the choice)

| local epochs | runs | mean val AUC, primary (best round) | mean val AUC, final round |
|---|---|---|---|
| 1 | 9 | 0.9246 | 0.9163 |
| 3 | 9 | 0.9316 | 0.9164 |
| 5 **<- chosen** | 9 | 0.9321 | 0.9173 |

**CHOSEN HEADLINE SETTING: local_epochs = 5** (chosen before any test score was computed).

Test set: 3263 rows, 409 attacks (199 Spoofing + 210 Data Alteration). **Always-predict-normal accuracy: 0.8747.** Every honest run scored the test set exactly once ([1] call).

## 2. as_published: the authors' protocol

Final round, threshold 0.5, pooled per-client validation slices (the authors' only evaluation set). Accuracy / precision / recall in %.

| clients | val rows / attacks | always-normal acc | accuracy % | precision % | recall % | AUC | recall Spoofing % | recall Data Alteration % | paper Table III (acc / prec / rec %) |
|---|---|---|---|---|---|---|---|---|---|
| 15 | 1635 / 215 | 0.8685 | 89.15 ± 2.68 | 60.69 ± 14.02 | 59.38 ± 2.20 | 0.852 ± 0.005 | 22.73 ± 3.64 | 97.78 ± 1.45 | 90.64 / 70.39 / 49.76 |
| 10 | 1640 / 192 | 0.8829 | 86.40 ± 5.39 | 48.23 ± 12.62 | 75.69 ± 7.82 | 0.908 ± 0.002 | 51.74 ± 15.67 | 99.65 ± 0.60 | 91.40 / 65.05 / 61.42 |
| 5 | 1635 / 183 | 0.8881 | 90.01 ± 2.60 | 55.68 ± 9.13 | 69.58 ± 5.79 | 0.911 ± 0.016 | 44.22 ± 9.81 | 98.82 ± 1.18 | 90.70 / 56.40 / 76.63 |

## 3. Honest, HEADLINE: local_epochs = 5, PRIMARY model (best-validation-AUC round), test set

**Validation-tuned threshold**

| clients | accuracy | precision | recall | F1 | macro-F1 | normal recall | AUC | recall Spoofing | recall Data Alteration | threshold |
|---|---|---|---|---|---|---|---|---|---|---|
| 15 | 0.908 ± 0.008 | 0.615 ± 0.047 | 0.734 ± 0.051 | 0.667 ± 0.005 | 0.807 ± 0.005 | 0.933 ± 0.017 | 0.934 ± 0.005 | 0.464 ± 0.093 | 0.990 ± 0.013 | 0.940 ± 0.035 |
| 10 | 0.922 ± 0.004 | 0.684 ± 0.022 | 0.703 ± 0.005 | 0.693 ± 0.009 | 0.824 ± 0.006 | 0.953 ± 0.005 | 0.935 ± 0.001 | 0.399 ± 0.008 | 0.990 ± 0.016 | 0.977 ± 0.006 |
| 5 | 0.919 ± 0.009 | 0.651 ± 0.039 | 0.763 ± 0.015 | 0.702 ± 0.026 | 0.828 ± 0.016 | 0.941 ± 0.010 | 0.937 ± 0.013 | 0.513 ± 0.031 | 1.000 ± 0.000 | 0.970 ± 0.017 |
| all 9 runs | 0.916 ± 0.009 | 0.650 ± 0.044 | 0.733 ± 0.037 | 0.687 ± 0.021 | 0.819 ± 0.013 | 0.942 ± 0.013 | 0.935 ± 0.007 | 0.458 ± 0.070 | 0.994 ± 0.011 | 0.962 ± 0.026 |

**Threshold 0.5**

| clients | accuracy | precision | recall | F1 | macro-F1 | normal recall | AUC | recall Spoofing | recall Data Alteration | threshold |
|---|---|---|---|---|---|---|---|---|---|---|
| 15 | 0.832 ± 0.014 | 0.420 ± 0.020 | 0.878 ± 0.038 | 0.568 ± 0.014 | 0.732 ± 0.012 | 0.826 ± 0.021 | 0.934 ± 0.005 | 0.754 ± 0.072 | 0.995 ± 0.005 | 0.500 ± 0.000 |
| 10 | 0.829 ± 0.026 | 0.416 ± 0.036 | 0.876 ± 0.033 | 0.563 ± 0.027 | 0.728 ± 0.022 | 0.822 ± 0.034 | 0.935 ± 0.001 | 0.749 ± 0.063 | 0.997 ± 0.005 | 0.500 ± 0.000 |
| 5 | 0.845 ± 0.022 | 0.443 ± 0.041 | 0.886 ± 0.041 | 0.590 ± 0.033 | 0.747 ± 0.024 | 0.839 ± 0.029 | 0.937 ± 0.013 | 0.765 ± 0.084 | 1.000 ± 0.000 | 0.500 ± 0.000 |
| all 9 runs | 0.835 ± 0.020 | 0.427 ± 0.031 | 0.880 ± 0.032 | 0.573 ± 0.025 | 0.736 ± 0.019 | 0.829 ± 0.026 | 0.935 ± 0.007 | 0.756 ± 0.064 | 0.997 ± 0.004 | 0.500 ± 0.000 |

## 4. Honest, SECONDARY: local_epochs = 5, final-round model, test set

**Validation-tuned threshold**

| clients | accuracy | precision | recall | F1 | macro-F1 | normal recall | AUC | recall Spoofing | recall Data Alteration | threshold |
|---|---|---|---|---|---|---|---|---|---|---|
| 15 | 0.896 ± 0.011 | 0.565 ± 0.041 | 0.757 ± 0.033 | 0.646 ± 0.017 | 0.792 ± 0.012 | 0.915 ± 0.017 | 0.927 ± 0.005 | 0.503 ± 0.068 | 0.998 ± 0.003 | 0.980 ± 0.000 |
| 10 | 0.886 ± 0.010 | 0.533 ± 0.028 | 0.788 ± 0.023 | 0.635 ± 0.013 | 0.784 ± 0.010 | 0.900 ± 0.015 | 0.925 ± 0.001 | 0.568 ± 0.045 | 0.997 ± 0.003 | 0.980 ± 0.000 |
| 5 | 0.896 ± 0.012 | 0.563 ± 0.038 | 0.796 ± 0.027 | 0.659 ± 0.030 | 0.799 ± 0.018 | 0.911 ± 0.013 | 0.936 ± 0.011 | 0.583 ± 0.052 | 0.998 ± 0.003 | 0.903 ± 0.116 |
| all 9 runs | 0.893 ± 0.011 | 0.553 ± 0.035 | 0.780 ± 0.030 | 0.647 ± 0.021 | 0.792 ± 0.014 | 0.909 ± 0.015 | 0.929 ± 0.008 | 0.551 ± 0.061 | 0.998 ± 0.003 | 0.954 ± 0.069 |

**Threshold 0.5**

| clients | accuracy | precision | recall | F1 | macro-F1 | normal recall | AUC | recall Spoofing | recall Data Alteration | threshold |
|---|---|---|---|---|---|---|---|---|---|---|
| 15 | 0.801 ± 0.033 | 0.381 ± 0.037 | 0.913 ± 0.035 | 0.536 ± 0.032 | 0.705 ± 0.028 | 0.785 ± 0.042 | 0.927 ± 0.005 | 0.821 ± 0.072 | 1.000 ± 0.000 | 0.500 ± 0.000 |
| 10 | 0.790 ± 0.027 | 0.368 ± 0.031 | 0.919 ± 0.015 | 0.525 ± 0.030 | 0.695 ± 0.025 | 0.772 ± 0.032 | 0.925 ± 0.001 | 0.838 ± 0.030 | 0.997 ± 0.003 | 0.500 ± 0.000 |
| 5 | 0.846 ± 0.035 | 0.452 ± 0.069 | 0.898 ± 0.045 | 0.598 ± 0.051 | 0.751 ± 0.037 | 0.839 ± 0.046 | 0.936 ± 0.011 | 0.792 ± 0.091 | 0.998 ± 0.003 | 0.500 ± 0.000 |
| all 9 runs | 0.812 ± 0.038 | 0.400 ± 0.057 | 0.910 ± 0.031 | 0.553 ± 0.048 | 0.717 ± 0.037 | 0.798 ± 0.046 | 0.929 ± 0.008 | 0.817 ± 0.063 | 0.998 ± 0.002 | 0.500 ± 0.000 |

## 5. Comparison with the central DNN (step 7)

Central: one model trained on all the data, same test set, tuned threshold. Federated = headline (local_epochs 5), primary, tuned threshold.

| setting | F1 | recall | precision | AUC | recall Spoofing | recall Data Alteration |
|---|---|---|---|---|---|---|
| central DNN (step 7) | 0.721 ± 0.013 | 0.725 ± 0.005 | 0.718 ± 0.022 | 0.949 ± 0.002 | 0.434 ± 0.010 | 1.000 ± 0.000 |
| federated, 15 clients | 0.667 ± 0.005 | 0.734 ± 0.051 | 0.615 ± 0.047 | 0.934 ± 0.005 | 0.464 ± 0.093 | 0.990 ± 0.013 |
| federated, 10 clients | 0.693 ± 0.009 | 0.703 ± 0.005 | 0.684 ± 0.022 | 0.935 ± 0.001 | 0.399 ± 0.008 | 0.990 ± 0.016 |
| federated, 5 clients | 0.702 ± 0.026 | 0.763 ± 0.015 | 0.651 ± 0.039 | 0.937 ± 0.013 | 0.513 ± 0.031 | 1.000 ± 0.000 |

## 6. Other local-epochs settings (NOT the headline; test scores shown for completeness), primary model, tuned threshold

| local epochs | role | F1 | recall | precision | AUC | recall Spoofing | recall Data Alteration |
|---|---|---|---|---|---|---|---|
| 1 | authors' setting (reference) | 0.698 ± 0.017 | 0.665 ± 0.030 | 0.737 ± 0.041 | 0.931 ± 0.005 | 0.315 ± 0.064 | 0.996 ± 0.006 |
| 3 | not selected | 0.692 ± 0.010 | 0.716 ± 0.028 | 0.673 ± 0.036 | 0.938 ± 0.008 | 0.419 ± 0.057 | 0.997 ± 0.004 |
| 5 | HEADLINE | 0.687 ± 0.021 | 0.733 ± 0.037 | 0.650 ± 0.044 | 0.935 ± 0.007 | 0.458 ± 0.070 | 0.994 ± 0.011 |
