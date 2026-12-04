# 04 - The 2023 baseline and its evaluation: methodology (steps 1-9)

The earlier notes (`01`-`03`) document the replication of the **2025** paper. This note documents the work done afterwards on the **2023** paper (Mosaiyebzadeh et al., *Intrusion Detection System for IoHT Devices using Federated Learning*, INFOCOM Workshops 2023), the way it was evaluated, and what we learned about the differential-privacy runs of our `paper_2025` track. The code is in `our_work/baseline_2023/`; the results are in its `results/` folder.

## 1. Why

The replication audit (`references/SECIoHT_FL_Replication_Audit.pptx`, local only) concluded that matching a paper's printed numbers is not the same as reproducing its method. The 2023 paper is the better-specified of the two, and its authors' notebook was available, so we rebuilt it step by step and compared the paper, the notebook and our own corrected version. The 2023 paper has **no differential privacy**; it is a federated baseline.

## 2. The data pipeline: three modes, every difference accounted for

`baseline_2023/pipeline.py` exposes `build(mode, n_clients, seed, ...)` with three modes. Each audit finding is either reproduced on purpose (`as_published*`) or corrected (`honest`); nothing is fixed silently.

| # | Finding in the authors' notebook | `as_published` | `honest` |
|---|---|---|---|
| F1 | their file has 35 features: `Dport` was also removed (`Dport` is 1111 in every row, so it carries no information) | drop `Dport` | keep it (36 features) |
| F2 | three rows have text in `Sport` | fill with 0, keep all 16,318 rows (**our assumption**: that step is not in their notebook) | drop the 3 rows (16,315) |
| F3 | their CSV carries a row-index column `Unnamed: 0` | create it | never create it |
| F4 | **column bug**: `df[df.columns.difference(['Label'])] = scaled` writes sorted names against file-ordered values, so scaled `Temp` lands in `Unnamed: 0` (then dropped) and the scaled row index lands in `DIA` | reproduce exactly | assign by one explicit column list |
| F5 | no test set: each client is split 90/10 and the pooled 10 % slices are the reported evaluation | reproduce | stratified 80/20 **test set held out first**, then 15 % validation |
| F6 | contiguous client chunks, each shuffled | reproduce | IID split of the training part |
| F7 | one `StandardScaler` per client, fitted on the unbalanced split | reproduce | **one global scaler** fitted on the union of the clients' training rows, used for training, validation and test |
| F8 | 2 normals kept per attack | 2:1 | 1:1 (configurable) |
| F9 | unseeded `random.sample` | seeded (their run cannot be repeated exactly) | seeded |
| F10 | the notebook never removes NaNs/duplicates (the public file has none) | no step | step run, asserted to remove 0 rows |
| F11 | `np.array_split` on a DataFrame | split row positions | same |

`as_published_fixed` is `as_published` with only F4 fixed. **87 checks** (`audit/check_pipeline.py`) reproduce the notebook's printed numbers: 37 columns in order, client 1 = 935 normal / 153 attack, the first five shuffled row numbers, all 15 attack counts, 5,493 balanced training examples, 1,635 pooled validation rows (215 attacks), and the column bug by *value* (the column named `DIA` holds the row index, no column holds `Temp`). The 10- and 5-client data files were made outside the authors' notebook, so those two are reported, not required to match (ours: 192 and 183 validation attacks against their 197 and 184).

## 3. Model and training

* **Model** (`fl2023.py`): 36 (or 35) -> 64 -> 64 -> 32 -> 1 logit, ReLU, BCE-with-logits, **Keras-style initialisation** (Glorot-uniform weights, zero biases). 8,641 parameters.
* **Central** (step 7): Adam lr 0.01, epsilon 1e-7, batch 1024, 100 epochs; the best-validation-AUC checkpoint is kept; the F1-maximising threshold is chosen on validation; the test set is scored once per seed through a **one-shot guard** (`OneShotTest`, counted).
* **Federated** (step 8, `fedtrain.py`), mirroring TensorFlow Federated: every round each client trains `local_epochs` epochs (1 for the authors) on its own balanced rows with **one fresh Adam (lr 0.01) per client per round**; the server averages the weight **deltas weighted by number of examples** and takes one step of its own persistent Adam (lr 0.05). 100 rounds. The paper's "epochs 100" are these rounds. Training is pinned to one torch thread so a seed gives the same result however many CPU threads the machine has (with several threads the same seed gave visibly different results; across operating systems tiny floating-point differences remain).
* No differential privacy anywhere in this part.

## 4. Evaluation protocol (step 9, `evaluate.py`)

The order of events is fixed in code so the test set cannot influence a decision:

1. **Train** every configuration using training and validation data only.
2. **Pre-register** (`results/step9_preregistration.md`): the primary honest result is the best-validation-AUC round (the final round is secondary); the headline `local_epochs` is the one with the highest mean validation AUC over the 9 runs (15/10/5 clients x seeds 0-2), ties to fewer epochs; `local_epochs = 1` (the authors') is always the reference. Its SHA-256 is stored in every test row.
3. **Score the honest test set once per run**, both checkpoints in that single call, at threshold 0.5 and at the validation-tuned threshold.

`as_published` is evaluated the authors' way (final round, threshold 0.5, pooled validation slices) and never touches the test set. Reported metrics: accuracy, precision, recall, F1, macro-F1, normal-class recall, AUC, the confusion matrix, **recall for Spoofing and Data Alteration separately**, and the always-normal baseline (0.8747) next to every table. **30 checks** (`audit/check_step9.py`) cover the ordering, the single test look, the same test set as the central model (hash), the local-epoch mechanics, bit-for-bit reproduction of three re-trained runs, and that the `local_epochs = 1` runs equal the step-8 logs exactly.

## 5. What we found

* The authors' protocol, rebuilt: accuracy and precision at 15 and 5 clients fall inside our 3-seed range of the paper's Table III; recall does not match at any client count; 10 clients does not match. Seed-to-seed spread is large, and the authors' run is one unseeded draw.
* On our held-out test set the federated 2023 DNN reaches F1 0.687 ± 0.021 (headline, 5 local epochs) and 0.698 ± 0.017 at the authors' 1 local epoch, against 0.721 ± 0.013 central: federation costs about 0.03 F1. The validation-chosen setting is not the best on the test set; the differences are within the seed noise, and it was not re-selected.
* **Spoofing is the weak point.** Data Alteration is caught at about 99 % everywhere; Spoofing at 31-46 %.
* **The DP "recall plateau" explained** (`paper_2025/per_attack_dp.py`): in our `paper_2025` track's DP runs overall recall sits at 0.514-0.519 for every epsilon (0.43 to 24.5). That is exactly *all Data Alteration, almost no Spoofing*: 99-100 % of Data Alteration and 0.5-1.3 % of Spoofing, against 210/409 = 0.5134 predicted. Privacy-trained models lose Spoofing detection entirely. (The strict criterion written down in advance - recall band 0.45-0.60 - was formally not met because the band also caught three plain-SGD models; a narrower reading, defined afterwards and labelled as such, is met. Both are reported.)
* **Threshold sensitivity** (post-hoc, `results/step9_threshold_sensitivity.md`): the pre-registered grid stopped at 0.98 and many tuned thresholds sat at its edge. An extended grid (to 0.999, tuned on validation) moves the headline F1 from 0.687 to 0.698 (paired +0.011 ± 0.018, within noise), trading recall for precision. It needed a second look at the test set, so it is labelled post-hoc and the pre-registered results stand.

## 6. Limits

* Our results are on a held-out test set built from the public file; the authors' numbers come from validation slices of their own pipeline. They are comparable in spirit, not numerically.
* TensorFlow Federated and PyTorch place Adam's epsilon slightly differently; the authors' run was unseeded; the authors' 10- and 5-client files are not recoverable. An exact match was never expected.
* Three runs (seeds) per configuration; a 409-attack test set. Differences under about 0.02 F1 should not be read as real.
* The DP finding comes from re-training the `paper_2025` track's DP runs (predictions had not been stored). The re-run reproduced all 60 logged confusion-count rows and thresholds exactly; AUC differs by at most 1.3e-6.

## 7. Reproduce

From `our_work/`: `python -m baseline_2023.audit.check_pipeline`, then `python -m baseline_2023.fl2023`, `python -m baseline_2023.fedtrain`, `python -m baseline_2023.evaluate` (each followed by its `audit/check_*` script), and `python -m paper_2025.per_attack_dp` (about 13 minutes). Notebooks `02`-`05` in `our_work/notebooks/` only display the logged results.
