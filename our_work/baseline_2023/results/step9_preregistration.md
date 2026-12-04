# Step 9 - decisions fixed BEFORE any test set is scored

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
