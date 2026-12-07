# Spoofing verification study - pre-registration

Written and committed **before** any result of this study exists. `run_study.py` refuses to run unless this exact file is committed and unmodified, and it stores the file's SHA-256 in every result row. Anything done after seeing results is labelled POST-HOC in the summary.

## Why this study exists

Gradient boosting catches 75-85 % of Spoofing on our random split, while neural nets (and especially the DP models) catch 1-45 %. Before trying to *improve* Spoofing detection we must know whether the easy Spoofing score on the random split is real signal or an artefact of how the public file is ordered / split (neighbouring rows of the same attack burst in train and test). This study measures that; it does not try to improve anything.

## Data

The honest pipeline's cleaned data, in public-file row order: `baseline_2023.pipeline.run_until("honest", 1, seed, upto=2)` (16,318 rows, the 3 rows with a text `Sport` dropped -> 16,315 rows, 36 features: 28 network, 8 biometric). "File position" = the public row number (`df.index`). No MAC / IP / address column is a model input (Section "Out of scope").

Let `n` = number of cleaned rows, in file order.

## Protocols (test / validation / train)

Validation exists only to choose the decision threshold (and, for the DNN, the checkpoint). It is cut from the non-test rows in the way that matches the protocol.

| id | test set | validation set | train set |
|---|---|---|---|
| **a_random** | stratified random 20 % (`train_test_split`, seed 42, exactly the existing honest split) | stratified random 15 % of the rest (seed 42) | the rest |
| **b_time** | the **last** `ceil(0.2 n)` rows of the file | the last `ceil(0.15 m)` rows of the remaining `m` rows | the first rows |
| **c10_blocks**, **c20_blocks**, **c40_blocks** | cut the file into K = 10 / 20 / 40 contiguous near-equal blocks (`np.array_split`); test = every 5th block (0-based index 4, 9, 14, ...), i.e. 20 % of the rows | among the non-test blocks (in order), those with rank `% 7 == 3` | the other non-test blocks |

Sanity requirement checked by the script: `a_random` reproduces the existing honest split row for row.

**Degenerate-protocol guard.** If a protocol's test set has fewer than 20 rows of Spoofing or fewer than 20 of Data Alteration, or its train or validation set has fewer than 20 of either type, metrics that need that type are reported as `not estimable` rather than computed. Counts per protocol and set are written to `results/protocol_counts.md`.

## Models

Both are fitted on the protocol's train set only; the test set is scored once per (protocol, ablation, model, task, seed).

* **GBT**: `HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced", early_stopping=False, random_state=seed)` on the **unbalanced** training rows, raw (unscaled) features. (No internal random validation split, so no neighbour leakage through early stopping.) It has no sampling randomness, so seeds 0-2 are expected to give identical results; we still run them and report whether they do.
* **DNN**: the step 7 central DNN, unchanged (`baseline_2023.fl2023.make_model` + `train_central`: 36-64-64-32-1, Adam 0.01, batch 1024, 100 epochs, best validation-AUC checkpoint). Preparation exactly as the honest pipeline: one `StandardScaler` fitted on the unbalanced training rows (sorted by file position), training rows presented in the order of `RandomState(seed).permutation`, then 1 normal per attack sampled with `RandomState(seed)`. Validation and test are scaled, never balanced. One torch thread. For `a_random` + all features + full task this must reproduce the logged step-7 confusion counts for seeds 0-2 (`baseline_2023/results/results.jsonl`, `+thr` rows); the script reports whether it does.
* Seeds: 0, 1, 2. Mean and standard deviation (population, over seeds) are reported.

## Tasks (all with the same test rows of the protocol)

1. **spoof**: normal vs Spoofing only (train / validation / test restricted to normal + Spoofing rows).
2. **da**: normal vs Data Alteration only (same, with Data Alteration).
3. **full**: normal vs any attack (the existing binary task), with recall reported per attack type, plus the AUC of Spoofing-vs-normal and DA-vs-normal computed from this one model's scores on the corresponding test subset.

## Metrics (per run)

AUC; and at **two** thresholds, 0.5 and the validation-F1-tuned threshold (grid 0.02-0.98, `stages.s6_evaluation.metrics.best_threshold`): recall of the attack class, precision, F1, accuracy and the confusion counts. Task `full` adds recall of Spoofing and of Data Alteration at each threshold. **The tuned threshold is the primary one for recall.**

## Feature ablations (every protocol, both models, all three tasks)

| id | features |
|---|---|
| all | all 36 |
| no_Sport | all except `Sport` |
| no_Sport_Temp | all except `Sport` and `Temp` |
| only_Sport_Temp | `Sport`, `Temp` |
| network_only | the 28 network columns (Sport, Dport, SrcBytes ... Rate, incl. `Sport`/`Dport`) |
| biometric_only | the 8 biometric columns (Temp, SpO2, Pulse_Rate, SYS, DIA, Heart_rate, Resp_Rate, ST) |
| network_no_Sport | the network columns without `Sport` (extra, added now because `network_only` still contains Sport) |

## Neighbour rate

For each protocol: the share of **test Spoofing rows** that have at least one **train** Spoofing row with file position within +/-5 (also reported against train+validation, and the same for Data Alteration). Control: the same statistic with the Spoofing (resp. Data Alteration) labels replaced by a uniformly random set of file positions of the same size, 200 shuffles, mean reported. File layout (number of contiguous runs and run lengths of each category) is also reported, as description.

## Identifier crosstab (report only)

Crosstab of `SrcAddr` and of `SrcMac` by `Attack Category` over the whole file (counts; number of distinct values; values that occur in only one category). These columns are **not** used as features anywhere in this study.

## Reading rules (fixed now)

Let `AUC_S(p)` be the GBT/DNN Spoofing-vs-normal AUC (task `spoof`, all features, mean over seeds) under protocol p. A protocol is only used if the degenerate-protocol guard passes.

* **R1 - temporal / neighbour dependence of Spoofing.** *Evidence of leakage* if, for **both** models, `AUC_S(a_random) - AUC_S(c20_blocks) >= 0.05`. *No evidence* if, for both models, `|AUC_S(a_random) - AUC_S(p)| <= 0.02` for all three block protocols. Anything else: *inconclusive*. The same differences are reported for recall (tuned, task `spoof`; a drop >= 0.15 is called large) and for Data Alteration, descriptively. `b_time` is reported but is **not** part of R1 (a time split also changes the class mix and any drift in the file, so it cannot isolate neighbour leakage).
* **R2 - single-feature shortcut.** Under `a_random`, `only_Sport_Temp` is a *shortcut* if its `AUC_S` is within 0.05 of the `all` `AUC_S` for either model. Its *dependence on neighbours* is read from whether `AUC_S(only_Sport_Temp)` drops by >= 0.05 from `a_random` to `c20_blocks`. The effect of removing the features is read from `no_Sport` and `no_Sport_Temp` against `all` (a drop of >= 0.05 is called large).
* **R3 - neighbour rate.** Clustering is *indicated* if the observed rate under a protocol exceeds its shuffled control by >= 0.10; the rate under the block protocols is compared with `a_random` to show how much each protocol removes.
* All statements are about this file, this feature set and these two model families; no claim is made beyond them.

## Out of scope (deliberately)

No attempt to improve Spoofing, no MAC / IP / address features, no federated or DP runs, no change to any existing track (`stages/`, `baseline_2023/`, `paper_2025/`, `moe/` are imported, never edited).
