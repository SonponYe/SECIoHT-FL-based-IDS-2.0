# Operating-point study (threshold by false-alarm rate) - pre-registration

Written and committed **before** any result of this study exists. `scores.py` refuses to run unless this exact file is committed and unmodified and stores its SHA-256 with the scores. Part B below is explicitly **post-hoc** and is labelled so everywhere.

## Why

In the follow-up study the validation-F1-tuned threshold transferred badly under differential privacy: Spoofing recall for `net+W10` under DP is 0.09-0.24 at the tuned threshold and about 0 at 0.5, although the Spoofing-vs-normal AUC is 0.79-0.80. The AUC says the *ranking* is useful; the threshold rule is what fails. This study fixes the **false-alarm budget** instead (flag the highest-scoring 1 / 5 / 10 % of validation normals' worth of traffic) and reports what is caught on the test blocks at that budget.

## Models and data (identical to the follow-up DP step, `followup/dp_run.py`)

Federated 2025-paper DNN, 3 IID clients, 10 rounds x 3 local epochs, honest recipe, class weights inside clients; configurations **`net`** (27 network columns without `Sport`) and **`net+W10`** (those + 10-flow past-window mean/std of nine columns, 45 columns), each **without DP** and **with DP** (`DP eps-matched 0.44 clip=1 opt=<recipe>`, delta 1e-4, persistent accountant). Protocols **`c10_blocks`, `c20_blocks` (primary), `c40_blocks`** (the random split is not used). Seeds 0, 1, 2. Task: the full binary task (normal vs any attack). The scores are produced by re-running exactly those jobs while storing the validation and test probabilities (`scores.py`); the run **must reproduce** the logged confusion counts and thresholds of `followup/results/dp.jsonl` for the same (config, protocol, seed, dp), otherwise the study stops (reported either way).

## Part A - threshold by false-alarm rate (pre-registered)

For a model with validation labels y and scores p, and a target rate r in {0.01, 0.05, 0.10}: let n0 = number of normal validation rows, k = floor(r * n0), and t = the (k+1)-th largest score among the normal validation rows. The decision rule is **flag if p > t**. By construction at most k validation normals (<= r) are flagged (ties can only lower this). No test row is used in choosing t.

Reported on the test blocks, per (protocol, configuration, DP/no DP, rate), mean +/- std over seeds: **realised test false-alarm rate** (flagged normal rows / normal rows), **Spoofing recall**, **Data Alteration recall**, **precision** (TP / flagged, attacks vs normal) and the realised validation false-alarm rate. Also reported, for the same cells, the numbers of the F1-tuned threshold from `followup/results/dp.jsonl` for comparison. The three block protocols are also summarised as a simple mean of the three protocol means.

**Pooling.** Pooling validation normals across folds is **not done**, deliberately: every model has exactly one validation set, and different protocols or seeds are different trained models whose scores are not on a common scale, so pooling their normals would not define a threshold for any one of them. The validation sets are 1,395 / 1,441 / 1,770 normal rows (c10 / c20 / c40): at 5 % the threshold rests on 69-88 rows, at 10 % on 139-177, at **1 % on only 13-17 rows**, which is coarse; the 1 % rows are reported but labelled coarse, and the realised test false-alarm rate shows how well each budget transferred.

## Reading rules (fixed now)

* **O1 - the budget transfers** at rate r for a cell if the mean realised test false-alarm rate is within a factor 2 of r (0.5 r <= rate <= 2 r). Reported per cell.
* **O2 - useful Spoofing detection at 5 %**: for a (configuration, DP/no DP), the mean Spoofing recall at r = 0.05 is >= 0.30 under **each** of the three block protocols *and* O1 holds at 5 % for those cells. Otherwise "not useful at 5 %".
* **O3 - the fixed budget beats F1 tuning** for a cell if its mean Spoofing recall at r = 0.05 or 0.10 exceeds the F1-tuned Spoofing recall in the same cell by >= 0.10 while its mean precision is not lower by more than 0.15. Descriptive; no model is selected from it.
* Data Alteration recall is reported to show what the budget costs / buys for the easy attack; it enters no rule.

## Part B - burst onset (POST-HOC, labelled; added after the follow-up results were seen)

Same stored scores. For `net+W10` (and `net` for reference), under the block protocols, with and without DP: a **burst** is a maximal run of consecutive cleaned rows of one attack type inside the test blocks (Spoofing; Data Alteration for comparison). Position within the burst is counted from its first row in the test block (1-based). Bursts cut by a block boundary at their start (the row before the run is the same type but lies in another block) are counted separately; the **headline uses only bursts whose onset lies inside the test block**. Reported at (i) the validation-F1-tuned threshold and (ii) the 5 % false-alarm threshold of Part A: the number of bursts, the share detected at all, the position of the first flagged row (median, share by 1-3 / 4-10 / 11+ / never), and **recall by position bucket (rows 1-3, 4-10, 11+)**, mean over seeds. Nothing is selected from Part B and no reading rule is attached to it.

## Out of scope

No change to any existing track or to earlier results; no model selection on test blocks; nothing is pushed by this study's scripts.
