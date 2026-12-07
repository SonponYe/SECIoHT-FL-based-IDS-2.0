# Spoofing follow-up study - pre-registration

Written and committed **before** any result of this study exists. The runners refuse to start unless this exact file is committed and unmodified, and store its SHA-256 in every result row. Anything done after seeing results is labelled POST-HOC.

Builds on `spoofing/PREREGISTRATION.md` and its results (`spoofing/results/summary.md`): on the random split Spoofing looks learnable (gradient boosting AUC 0.98) but under time / block splits it falls to AUC 0.49-0.63, because attacks come in bursts of ~24 consecutive rows. Data Alteration is unaffected (AUC ~1.0). Network features without `Sport` kept an AUC of about 0.73-0.75 under every split. This study asks whether that signal is real, what carries it, and whether past-window or identifier features add to it.

## Evaluation protocol

**Primary: `c20_blocks`** (file cut into 20 contiguous blocks, every 5th block is test, validation = non-test blocks with rank % 7 == 3, as in `spoofing/data.py`). **Also: `c10_blocks`, `c40_blocks`.** **`a_random` (the existing random stratified split) is reported only for comparison** and never used to decide anything. Seeds 0, 1, 2; models: gradient boosting (GBT, same settings as the first study: `HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced", early_stopping=False)`, deterministic) and the step 7 DNN (same preparation as the first study). Degenerate-protocol guard as in the first study.

Tasks: **spoof** (normal vs Spoofing only) and **full** (normal vs any attack, recall per attack type). Metrics per run as in the first study (AUC; recall, precision, F1 at the validation-tuned threshold and at 0.5; per-type recall and Spoofing-in-full AUC for `full`). Mean +/- std over seeds. The test set is scored once per (configuration, protocol, model, task, seed).

## Feature configurations

Base column sets (from `spoofing/data.py`): `net` = the 27 network columns without `Sport` (`network_no_Sport`); `x34` = all columns except `Sport` and `Temp` (`no_Sport_Temp`, 34 columns). `Sport` and `Temp` are in no configuration of this study.

**(b) Window features.** For a flow at file position i and window length k in {5, 10, 25}: for each of the nine columns `DstJitter, SrcJitter, SIntPkt, DIntPkt, Dur, SrcBytes, DstBytes, Load, Rate`, the mean and the standard deviation (population, ddof 0) of that column over the **previous** k flows (rows i-k .. i-1, the current row excluded, so there is no look-ahead), giving 18 columns per k. Windows are computed **within each block of the protocol's block partition** (K = 10 / 20 / 40 contiguous blocks of the cleaned rows) and never cross a block boundary; with fewer than k past rows in the block the available past rows are used. The first row of every block has no past row: its window values are NaN (GBT handles NaN natively; for the DNN they are set to the training mean, i.e. 0 after scaling). For `a_random` the windows are the ones computed within the 20-block partition. Window features use feature values only, never labels.

**(c) Identifier-based features** (labelled as such everywhere; computed once over the cleaned rows in file order from `SrcAddr` and `SrcMac`; never mixed into the non-identifier results):
* `ID1` (as specified): 1 if this row's `SrcAddr` has been seen **earlier in the file** with a different `SrcMac`.
* `ID2` (added by us, see note): 1 if this row's `SrcMac` differs from the `SrcMac` this `SrcAddr` was **first seen** with.

Note, fixed now from the definitions and the identifier crosstab (no model result): the file has one `SrcAddr`; normal rows have one `SrcMac`, and both attack types share one other `SrcMac`; the first 105 cleaned rows are normal. Consequently `ID1` is 1 for every row after the first attack row, normal or not (a step function of the file position, not a detector), while `ID2` equals the attack label exactly. So the statement that identifiers make this dataset near-trivial because there is one attacker MAC is true of `ID2` and of the raw `SrcMac`, **not** of `ID1` as literally defined; both are reported, and neither can separate Spoofing from Data Alteration (they share the attacker MAC).

Configurations (17):

| id | columns |
|---|---|
| `net` | 27 network columns (reference) |
| `x34` | 34 columns (reference) |
| `W5`, `W10`, `W25` | window features only (18 columns) |
| `net+W5`, `net+W10`, `net+W25` | `net` + window features |
| `x34+W5`, `x34+W10`, `x34+W25` | `x34` + window features |
| `ID1` | the `ID1` flag alone  *(identifier-based)* |
| `ID1+net+W5`, `ID1+net+W10`, `ID1+net+W25` | `ID1` + `net+Wk`  *(identifier-based)* |
| `ID2` | the `ID2` flag alone  *(identifier-based)* |
| `ID2+net+W10` | `ID2` + `net+W10`  *(identifier-based)* |

## (a) Which features carry the `net` signal

Permutation importance of the GBT trained on `net` (task spoof) for `c10_blocks`, `c20_blocks`, `c40_blocks` (and `a_random` for comparison), computed **on the held-out test blocks only** (their normal + Spoofing rows): the drop in test AUC when one column is shuffled (10 repeats, `random_state=0`, mean reported), for each single column and for these pre-set groups: bytes_load (SrcBytes, DstBytes, TotBytes, SrcLoad, DstLoad, Load, Rate), packet_size (sMaxPktSz, dMaxPktSz, sMinPktSz, dMinPktSz, TotPkts), timing (SIntPkt, DIntPkt, SIntPktAct, DIntPktAct, SrcJitter, DstJitter, SrcGap, DstGap, Dur), loss (Loss, pLoss, pSrcLoss, pDstLoss), other (Dport, Trans). Diagnostic only: nothing is selected or tuned from it. A column / group is called a *carrier* if its mean AUC drop is >= 0.01 under at least two of the three block protocols.

## Reading rules (fixed now)

* **F1 - the `net` signal is confirmed** if, for **both** models, the mean spoof-task AUC of `net` is >= 0.70 under **each** of `c10_blocks`, `c20_blocks`, `c40_blocks`; otherwise not confirmed.
* **F2 - a gain is real** for a model if the configuration's mean spoof-task AUC exceeds its reference's by >= 0.03 under **every one** of the three block protocols (reference: `net` for `W{k}` and `net+W{k}`; `x34` for `x34+W{k}`; configurations are also compared with `net`). A gain is *robust* if it is real for both models. A gain seen only on `a_random` or only under some block protocols is **not** real. Identifier-based configurations are judged separately and are never counted as a gain.
* **F3 - candidates for differential privacy** (step 3 below): non-identifier configurations whose mean step 7 DNN spoof-task AUC is >= 0.70 under each of the three block protocols; the (up to) 4 with the highest mean over the three protocols are run. (If `net` qualifies it is among them.)

## Step 3: differential privacy for the candidates

For each candidate, protocols `c10_blocks`, `c20_blocks`, `c40_blocks` (+ `a_random` for comparison), seeds 0-2, task `full`: the same federated setup as `paper_2025/per_attack_dp.py` - 3 IID clients (`iid_parts`), 10 rounds x 3 local epochs, the honest recipe (`load_recipe("honest")`), the 2025 paper's DNN (`stages.s2_models.dnn.DNN`, input width = the configuration's), Opacus DP-SGD with a persistent per-client accountant (`stages.s4_federated.simulation.run_fl`), the setting `DP eps-matched 0.44 clip=1 opt=<recipe optimiser>` (target epsilon 0.44, delta 1e-4), plus the identical federation with no DP for attribution. Scaling: `StandardScaler` fitted on the unbalanced training rows; class weights inside each client (no resampling); the decision threshold is tuned on the validation blocks. Reported: Spoofing recall and Data Alteration recall (tuned threshold and 0.5), Spoofing-vs-normal AUC from the same scores, AUC, F1, precision, and the epsilon actually spent. If no configuration qualifies under F3, step 3 is not run and that is reported.

## Out of scope

No change to any existing track or to the first study's files; no tuning on the test blocks; nothing is pushed.
