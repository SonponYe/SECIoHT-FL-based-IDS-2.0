# baseline_2023: a reconstruction of the 2023 DNN-FL paper

**Source:** F. Mosaiyebzadeh, S. Pouriyeh, R. M. Parizi, M. Han, D. M. Batista, *Intrusion Detection System for IoHT Devices using Federated Learning*, IEEE INFOCOM 2023 Workshops (AidTSP). The PDF is kept locally in `references/` (not committed: third-party licence). Authors' code: `github.com/fatemehm/Federated-Learning-IDS`.

**Why it is here (the audit's "Task A"):** it is the earlier, simpler paper by the same group. It gives a transparent federated baseline **without differential privacy**, on the same WUSTL dataset. It is a better-specified starting point than the 2025 paper, and it is a fair "what did federated learning alone achieve" reference.

## Status (steps 1-9 done)

The data side of the 2023 paper was rebuilt **from the authors' own notebook** (`references/authors_2023_DNN_FL_based_IDS.ipynb`, local only), in three modes, then trained and evaluated:

| Step | What | Code | Checks | Notebook |
|---|---|---|---|---|
| 1-6 | data, cleaning, split, client partition, scaling, balancing - `as_published` (the authors' notebook, bug included), `as_published_fixed`, `honest` | `pipeline.py` | `audit/check_pipeline.py` (87) | `02_baseline_2023_data` |
| 7 | the 64-64-32-1 DNN with Keras-style init, trained centrally on `honest` | `fl2023.py` | `audit/check_central_dnn.py` (23) | `03_baseline_2023_dnn` |
| 8 | federated training: FedAvg + server Adam, 100 rounds, 5/10/15 clients, no DP | `fedtrain.py` | `audit/check_federated.py` (27) | `04_baseline_2023_federated` |
| 9 | evaluation: train, **pre-register**, then score the honest test set once per run | `evaluate.py` | `audit/check_step9.py` (30) | `05_baseline_2023_evaluation` |
| post-hoc | threshold sensitivity (extended grid to 0.999) - **not a result** | `threshold_sensitivity.py` | `audit/check_threshold_sensitivity.py` (11) | - |

Run from `our_work/` (results go to `baseline_2023/results/`):

```bash
python -m baseline_2023.audit.check_pipeline            # steps 1-6 acceptance checks
python -m baseline_2023.fl2023                          # step 7: central DNN, seeds 0-2
python -m baseline_2023.fedtrain                        # step 8: federated, 3 modes x 15/10/5 clients x 3 seeds
python -m baseline_2023.evaluate                        # step 9: ~5 minutes on 3 processes
python -m baseline_2023.threshold_sensitivity           # post-hoc sensitivity (re-trains the 27 honest runs)
```

`run.py`, `preprocessing.py`, `training.py` and `federated.py` are the **first reconstruction** (random IID shards, 50/50 balancing, one global scaler). It is **superseded** by the modules above and kept only because Kaggle notebook `07_baseline_2023` still calls it (that notebook is marked superseded). Do not use its numbers.

Full methodology and results: [`docs/04-baseline-2023-methodology.md`](../../docs/04-baseline-2023-methodology.md). Section 7 below has the results; section 8 lists what was corrected along the way.

## 1. The paper, step by step

| # | Step | What the paper says | Where |
|---|---|---|---|
| 1 | **Goal** | Federated deep neural network (DNN-FL) to detect attacks in IoHT traffic; no data leaves a hospital. | I, III |
| 2 | **Dataset 1: wustl-ehms-2020** | Built by Hady et al. on a medical testbed (ECG, SpO2, temperature, blood-pressure sensors) with a second computer launching attacks. **2,046 attack + 14,272 normal rows (16,318)**, **36 features** (network + biometric), two attack categories: **spoofing** and **data alteration**. | IV-B1 |
| 3 | **Dataset 2: ECU-IoHT** | MySignals healthcare kit; **7 network features** (source, destination, protocol, type of attack...); 4 attack types (ARP spoofing, DoS, nmap scan, smurf). Counts given as **87,754 normal, 23,453 attack**. | IV-B2 |
| 4 | **Client split** | The whole data set is divided into **5, 10 or 15 clients** *before* cleaning. | IV-C |
| 5 | **Cleaning** | Remove NaN values and duplicate rows. Label: 0 = normal, 1 = attack. | IV-C |
| 6 | **Balancing** | **Undersampling** of the majority class (cites an over/under-sampling overview). | IV-C |
| 7 | **Scaling** | `StandardScaler()` (the text says "0 to 1", which is not what StandardScaler does). | IV-C |
| 8 | **Model** | 1 input layer, hidden layers of **64, 64, 32** neurons, ReLU, **1 output neuron with sigmoid**, binary cross-entropy. Architecture taken from Rey et al. (2022) and built in TensorFlow Federated. | III-B1 |
| 9 | **Federated setup (Table II)** | 15/10/5 participants; client optimizer **Adam, lr 0.01**; server optimizer **Adam, lr 0.05**; **100 epochs**; **batch 1024**; **100 rounds**. (The authors' notebook shows "100 epochs" is the same thing as the 100 rounds - see section 6.) | Table II |
| 10 | **Federated process** | Server sends the global model; each client trains locally; clients send weights; server **averages** them; repeat. | III-B1, Fig. 1 |
| 11 | **Centralised baselines** | **DNN** (64-64-32, lr 0.1, batch 20, sigmoid); **LSTM** (size 4, dropout 0.5, lr 0.1, 100 epochs, Adam, BCE); **CNN-LSTM** (LSTM size 20, dropout 0.2, lr 0.1, 100 epochs, Adam, BCE). Hyper-parameters tuned with `GridSearchCV`. | III-B2 |
| 12 | **Environment** | Google Colab, 12 GB RAM, 2 CPU cores; Pandas; TensorFlow/Keras/TFF. | IV-A |
| 13 | **Metrics** | Accuracy, precision, recall, loss, train and test time. (No F1, no confusion matrix, no AUC.) | IV |
| 14 | **Results (WUSTL)** | DNN-FL 10 clients: **91.40 % acc / 65.05 % precision / 61.42 % recall**; 15 clients 90.64/70.39/49.76; 5 clients 90.70/56.40/76.63; centralised DNN 90.52/93.00/88.00; CNN-LSTM 89.08/86/93; LSTM 76.69/79/73; SVM (from the dataset authors) 92.40. | Table III |
| 15 | **Results (ECU)** | DNN-FL 10 clients 98.47 % acc, 93.88 precision, 99.18 recall; the centralised models 94.5-94.7 % acc with 100 % recall. | Table IV |
| 16 | **Conclusion** | Federated learning gives "equivalent or best" performance and keeps data private; future work: CNN in FL, larger data sets. | V |

## 2. What the paper does NOT say (and what the FIRST reconstruction assumed)

*This table records the assumptions of the first reconstruction (`run.py`, superseded). The current pipeline instead reproduces the authors' notebook (`as_published`) or applies our own documented choices (`honest`); see `pipeline.py`'s docstring.*

| Missing detail | Our assumption (so the code can run) |
|---|---|
| Train/test split (ratio, method, stratified?) | Stratified 80/20 on real data, seed 42 - **the same test set as our `honest` protocol** (~12.5 % attack). Plus a 15 % validation slice from train. |
| Whether the **test set** was balanced | Real, imbalanced test set. Reason: from Table III's accuracy/precision/recall we can solve for the attack share of the test set (see section 3); the federated rows imply ~12 %. |
| How data is split across clients (IID?) | Random IID shards. |
| Whether undersampling happens before or after the split, and per client or globally | Each client undersamples **its own training shard** to 50/50 after the split. |
| Whether the scaler is fit per client or globally | One scaler fit on the real training part. |
| Whether "100 epochs" means local epochs per round | **No** (corrected after reading the authors' notebook, section 6): 100 is the number of rounds; local epochs are never set, so we use 1. |
| Server-side Adam details (betas, epsilon, what is "gradient") | PyTorch Adam defaults; the pseudo-gradient is (global - average of client weights), like TFF's `server_optimizer_fn`. |
| Optimizer and epochs of the centralised DNN | SGD lr 0.1, batch 20, 100 epochs. |
| Decision threshold | 0.5 (we also report a validation-tuned threshold). |
| Number of runs / seeds / error bars | None given. We use seeds 0, 1, 2 and report mean ± std. |
| How the metrics are computed in FL (global model or average of clients) | Global model on the shared test set. |
| What "train time 0.03-0.05 s" measures | Not interpretable for 100 rounds; we do not try to reproduce it. |

## 3. What the numbers imply

* **Attack share of each test set, back-solved** from accuracy *A*, precision *P*, recall *R*: errors = π·(1−R) + π·R·(1/P−1), so π = (1−A) / [(1−R) + R(1/P−1)].

  | Row | Implied attack share π |
  |---|---|
  | DNN-FL 15 / 10 / 5 clients | 13 % / 12 % / 11 % |
  | Centralised DNN, CNN-LSTM, LSTM | 51 % / 49 % / 50 % |

  So the federated models appear to have been scored on a **real, imbalanced** test set, and the centralised baselines on a **balanced** one. The paper's "federated is equivalent or better" comparison therefore mixes two different test sets.
* **Accuracy flatters the federated models.** With ~12 % attacks, "always normal" scores ~88 %, so 91.4 % is only ~3.5 points above it, and precision/recall (65 / 61) are far below the centralised DNN's (93 / 88).
* **F1 of the federated rows** (from the table): 15 clients 0.58, 10 clients 0.63, 5 clients 0.65. For comparison, on our `honest` held-out test set the rebuilt 2023 DNN trained federated reaches F1 0.687 ± 0.021 (headline setting) and 0.698 ± 0.017 at the authors' 1 local epoch (section 7); these are different test sets, so they are not directly comparable.
* **ECU-IoHT:** the paper states 87,754 *normal* and 23,453 *attack* rows. Our Stage 1 notes recorded the opposite (87,754 attack) and parked ECU because of it. Worth re-checking before calling that dataset artificial. The paper lists "type of attacks" among the 7 features; the notebook uses `Type` as the label, so that sentence is loose wording, not a leak (ECU was not analysed further).

## 4. How the code maps to the paper

| Paper step | File |
|---|---|
| 4-7 split, clean, undersample, scale | `pipeline.py` (`build()`, three modes) |
| 8 model | `model.py` (`DNN2023`) + Keras-style init in `fl2023.py` (`KerasDNN2023`) |
| 9, 11 centralised training | `fl2023.py` |
| 9-10 federated rounds with server Adam | `fedtrain.py` |
| 13-14 metrics, results, comparison with Table III | `evaluate.py`, `results/step9_report.md` |

## 5. Is the 2023 paper clearer than the 2025 one?

**Mostly yes, with limits.** (This compares the 2023 text I read in full against the 2025 paper *as described by the replication audit and by our own methodology notes* in `docs/`; I did not re-read the 2025 paper for this note.)

| Question | 2023 paper | 2025 paper |
|---|---|---|
| Architecture | Layer sizes, activation, output and loss all stated (64-64-32, ReLU, sigmoid, BCE) | DNN drawn as "(8x8)"; CNN gives layer sizes but no kernel/stride/pooling; audit found the notebook has 26 features and no conv layers |
| Training hyper-parameters | One table (Table II): optimizers, learning rates, batch, rounds, clients | "100 epochs" and "100 rounds" ambiguous; clip 1e-4 vs 1.0 in code; local epochs 100 vs 1; client count unspecified vs 2 |
| Preprocessing order | Listed in order (split into clients, clean, undersample, scale) | Oversampling described, undersampling in code (audit) |
| Dataset | Sizes given (2,046 / 14,272; 36 features) and they add up to the public file | Reported test sets (up to 27,297 rows) are larger than the public data (16,318); depends on a private file |
| Privacy | None - nothing to verify | Differential privacy with an epsilon whose accounting the audit questions |
| Code | Link given; paper and architecture roughly agree | Notebook output matches Table 4 but settings differ from the text |
| Evaluation protocol | **Not stated** (split, seeds, test set) | Also not fully stated |

So the 2023 paper is clearer about **what the model and the training are**, and its numbers are close enough to a real, imbalanced test set that we can reconstruct it. It is still **not a complete specification**: the split, the test-set construction, the seeds and the aggregation details are missing, and its centralised-vs-federated comparison uses different test sets. It also says nothing about privacy, which is the 2025 paper's main claim.

## 6. What the authors' own notebook shows (verified directly)

Source: the authors' notebook `DNN_FL_based_IDS.ipynb` (kept in `references/authors_2023_DNN_FL_based_IDS.ipynb`, untracked), read cell by cell. Their GitHub repo has three notebooks and **no data**. We rebuilt their data file from our public CSV and replayed their preprocessing: `audit/replay_column_bug.py` and `audit/index_leak_test.py`.

### 6.1 How many columns the paper really used

| | Count | Detail |
|---|---|---|
| Public WUSTL file | 45 columns | 43 data columns + `Attack Category` + `Label` |
| Paper text | **36 features** | "36 features (both network and biometric data)" |
| Authors' `clean_wustl.csv` | 37 columns | an index column `Unnamed: 0` + **35 features** + `Label` (notebook prints `[5 rows x 37 columns]`) |
| Fed to the model | **35 inputs** | **34 genuine features + the standardised row index**; temperature is lost (6.3) |

**Removed from the public file to make `clean_wustl.csv`:** `Dir`, `Flgs`, `SrcAddr`, `DstAddr`, `Dport`, `SrcMac`, `DstMac`, `Packet_num`, `Attack Category` (9 columns). Our `honest` pipeline removes the same list **except `Dport`** (8), which is why it keeps 36 features and they keep 35. **`Dport` is 1111 in all 16,318 rows, so it carries no information**: the 36-vs-35 difference changes nothing a model can learn (6 columns are constant in total, see section 8). Evidence: dropping exactly these 9 columns reproduces the notebook's printed `head()` (same 37 columns in the same order, `Sport` followed directly by `SrcBytes`), client 1's label counts (935 normal / 153 attack) and its shuffled row order (248, 204, 142, 472, 370). The columns hidden behind `...` in their printout are inferred from the count, not seen.

### 6.2 Preprocessing: paper vs notebook

| Step | Paper (Section IV-C) | Authors' notebook |
|---|---|---|
| Starting data | raw CSV | `clean_wustl.csv` (pre-cleaned, not shared); 16,318 rows, same order as the public file |
| Client split | "divided the total data into 5, 10, 15 clients" | `np.array_split` into **contiguous chunks** (saved as `wus1.csv` ... ), then each chunk shuffled (`random_state=13`). Attacks per chunk are fairly even (15 clients: 93-174 of 1,088 rows, 8.5-16 %), so the split is only mildly non-IID |
| NaN / duplicates | removed | **no code for it** in the notebook (the public file has none anyway) |
| Labels | 0 normal / 1 attack | already in the file |
| Train / test | not stated | per client **90 / 10** split (`random_state=1337`). **There is no test set**: the pooled 10 % splits (1,635 rows, 13.1 % attack, unbalanced) are the reported evaluation |
| Scaling | `StandardScaler` | `StandardScaler` **per client**, fit on that client's unbalanced training split (the comment above it says standardisation "actually hurts performance") |
| Column handling | not mentioned | `train_df[train_df.columns.difference(['Label'])] = train_features` (see 6.3) |
| Balancing | undersample to balance | random undersampling of normals to **2 normal : 1 attack**, training split only, via the unseeded `random.sample` (so not reproducible run to run). Validation stays unbalanced |
| Model | 64-64-32, sigmoid, BCE | 35 -> 64 -> 64 -> 32 -> 1, sigmoid, BCE |
| Federation | TFF FedAvg, Adam 0.01 client / 0.05 server, batch 1024, "epochs 100", "rounds 100" | same, but `EPOCHS = 100` is the loop over **rounds**; local epochs never set (TFF default: one pass). A client holds 246-1,088 rows (below or just above one batch of 1024), i.e. **one or two gradient steps per client per round** (corrected: an earlier version said one step) |
| Metrics | accuracy, precision, recall, loss | Keras metrics at threshold 0.5 on the pooled validation rows after round 100 (no model selection) |
| Timings | train 0.033-0.045 s | the timer is read **before** the training loop (prints ~5e-05 s), so the paper's timings are not meaningful |

The printed final metrics reproduce Table III exactly: 15 clients 0.9064 / 0.7039 / 0.4977 (loss 0.353), 10 clients 0.9140 / 0.6505 / 0.6142 (loss 0.256), 5 clients 0.9070.

### 6.3 The pandas line that rearranges the columns

`train_df.columns.difference(['Label'])` returns the column names **sorted alphabetically**, but `train_features` is in the **original** column order, so every standardised column is written into the wrong-named column. Replaying it on the rebuilt data shows two effects:

1. The column named `Unnamed: 0` (alphabetical position 28) receives the standardised **`Temp`** values. `make_tf_dataset` then drops the column named `Unnamed: 0`, so **temperature is thrown away**.
2. The standardised **row index** (original column 0) is written into the column named `DIA` and survives, so **the model is trained with the row's position in the file as an input feature**. The shuffled copy of the other 34 columns is harmless (the model is order-agnostic and train/validation are permuted identically).

How much it matters (`audit/index_leak_test.py`; pooled 15-client validation, MLP 64-64-32 as a stand-in, mean of 3 seeds): the index alone gives a weak signal (AUC 0.61-0.69). Training with it versus without it: AUC 0.972 vs 0.959, recall 0.91 vs 0.85, F1 0.73 vs 0.71. So the leak is **real but modest**; it does not explain the headline numbers on its own.

### 6.4 Consequences for our reconstruction

* The federated rows of Table III are scored on a **real, unbalanced** evaluation set (13.1 % attack), confirming our earlier back-solved 11-13 % attack share.
* With only ~100 rounds of one or two gradient steps, these federated models are lightly trained; their low recall (0.50 at 15 clients) is a property of that setup.
* **Done:** `pipeline.py` implements both the authors' pipeline (`as_published`, with and without the column bug) and our corrected one (`honest`), and its checks reproduce the notebook's printed numbers (client counts, attacks per client, 5,493 balanced examples, 1,635 evaluation rows).

## 7. Results of the rebuilt baseline (steps 7-9)

All numbers are mean ± sample std over seeds 0-2. The honest test set has 3,263 rows and 409 attacks (199 Spoofing + 210 Data Alteration); always predicting "normal" scores **0.8747**. Detail: `results/step9_report.md`.

**The authors' protocol (`as_published`: final round, threshold 0.5, pooled per-client validation slices, 1 local epoch)** against the paper's Table III:

| clients | ours accuracy / precision / recall % | paper Table III | our recall Spoofing / Data Alteration % |
|---|---|---|---|
| 15 | 89.15 / 60.69 / 59.38 | 90.64 / 70.39 / 49.76 | 22.7 / 97.8 |
| 10 | 86.40 / 48.23 / 75.69 | 91.40 / 65.05 / 61.42 | 51.7 / 99.7 |
| 5 | 90.01 / 55.68 / 69.58 | 90.70 / 56.40 / 76.63 | 44.2 / 98.8 |

Accuracy and precision at 15 and 5 clients lie inside our 3-seed range; recall is not matched at any client count, and 10 clients does not match (its data files were made outside the authors' notebook; ours has 192 validation attacks where theirs had 197). The seed-to-seed spread is large (precision 51.6-76.8 % at 15 clients), and the authors' run is a single unseeded draw.

**`honest` protocol, held-out test set, validation-tuned threshold** (pre-registered: headline = best-validation-AUC round, local epochs chosen by validation AUC = **5**):

| model | F1 | precision | recall | AUC | recall Spoofing | recall Data Alteration |
|---|---|---|---|---|---|---|
| 2023 DNN, central (step 7) | 0.721 ± 0.013 | 0.718 | 0.725 | 0.949 | 0.434 | 1.000 |
| 2023 DNN, federated, headline (5 local epochs, 9 runs) | 0.687 ± 0.021 | 0.650 | 0.733 | 0.935 | 0.458 | 0.994 |
| 2023 DNN, federated, authors' 1 local epoch (reference) | 0.698 ± 0.017 | 0.737 | 0.665 | 0.931 | 0.315 | 0.996 |
| same headline at threshold 0.5 | 0.573 ± 0.025 | 0.427 | 0.880 | 0.935 | 0.756 | 0.997 |

* Federation costs about 0.03 F1 (mostly precision), and the gap grows with the number of clients (0.667 at 15 clients, 0.693 at 10, 0.702 at 5).
* The pre-registered choice (5 local epochs) is **not** the best on the test set (F1 0.698 / 0.692 / 0.687 for 1 / 3 / 5 epochs); the differences are inside the seed noise (about ±0.02). It improves recall and Spoofing recall at the cost of precision. It was not re-selected.
* The best-validation-AUC round beats the final round on the test set (F1 0.687 vs 0.647).
* **Spoofing is the weak point everywhere**: Data Alteration is caught at about 99 %, Spoofing at only 31-46 % (tuned threshold; 0.434 for the central model).

**Threshold sensitivity (post-hoc, not a result; `results/step9_threshold_sensitivity.md`).** The pre-registered threshold grid stopped at 0.98 and 13 of 27 primary models sat at its edge. Re-tuning on validation with a grid extended to 0.999 moves the headline F1 from 0.687 to 0.698 (paired change +0.011 ± 0.018, within noise), raises precision (0.650 to 0.693) and lowers recall (0.733 to 0.705) and Spoofing recall (0.458 to 0.403). It required scoring the test set a second time, so it is labelled post-hoc and the pre-registered results stand.

**Differential privacy (paper_2025 track).** The "recall stuck at 0.52 whatever epsilon" of the DP runs is exactly *all of Data Alteration, almost none of Spoofing*: the momentum, clip-1 models catch 99-100 % of Data Alteration and 0.5-1.3 % of Spoofing at epsilon 0.43, 1.92 and 24.5 alike, and 210/409 = 0.5134 is the recall that predicts. Privacy noise removes essentially all Spoofing detection (central 0.434, federated without DP 0.458). Detail: `paper_2025/results/per_attack_dp.md`.

## 8. Corrections to earlier statements

Things stated earlier in this project (in conversations, READMEs, the audit deck) that later evidence changed. Listed so nothing is silently fixed.

| Earlier statement | Corrected | Evidence |
|---|---|---|
| The paper's "epochs 100" means 100 local epochs per round (first reconstruction) | 100 is the number of **rounds**; local epochs are never set (TFF default: 1) | the authors' notebook (`EPOCHS = 100` is the round loop) |
| One gradient step per client per round | **One or two** (clients hold 246-1,088 rows; batch 1024) | per-round batch counts in the notebook output (15 batches for 15 clients, 9 for 5 clients) |
| Removing `Dport` is "1 of 36 features, low impact" (audit deck) | `Dport` is **constant (1111) in every row**: no information at all. Six columns are constant: `Dport`, `SrcGap`, `DstGap`, `DIntPktAct`, `Trans`, `dMinPktSz` | `pipeline.py` reports them (`info["constant_columns"]`); they are reported, not dropped |
| Contiguous client chunks would be strongly non-IID | Only **mildly** uneven: 8.5-16 % attacks per chunk (15 clients) | attacks per client 93-174 of 1,088 rows |
| Temperature is "gone" after the column bug | It is not recoverable as a column (max |corr| 0.974), but the leaked **row index and `Sport`** correlate -0.97 to +0.96 with it *inside one client chunk* (time-ordered capture), so they act as partial stand-ins; pooled across clients the effect vanishes (about -0.02) | `check_pipeline.py`, check S5 |
| The `paper` protocol reproduces the paper's test set | It is only a **balanced-leak imitation** (SMOTE before the split, ~50 % attack). The 2023 authors have **no test set**: they score the pooled 10 % validation slices (13.1 % attack) | notebook cells 20-27 |
| The ECU-IoHT paper statement about "type of attacks" as a feature "would leak the label" | Loose wording, not a leak: the notebook uses `Type` as the label | notebook ECU cells |
| "Recall stuck near 0.52 under DP, so privacy noise is not the bottleneck" | The plateau is **Data Alteration solved, Spoofing lost** (section 7); the privacy-trained models lose Spoofing detection entirely | `paper_2025/results/per_attack_dp.md` |
| The step 8 federated training code handles several local epochs correctly | It did not: the client optimizer was rebuilt every local epoch (TFF builds one per client per round) and the training loss was divided by one epoch's rows. Neither matters at 1 epoch (all 27 step-8 runs reproduce exactly after the fix) but both mattered for 3 and 5 epochs, so `fedtrain.py` was fixed before step 9 | commit "fix local-epochs handling", `check_step9` (18 of 18 local_epochs-1 runs identical to step 8) |
| The tuned thresholds are fine | Many sit at the **edge of the search grid** (0.98). The extended-grid sensitivity (section 7) shows this matters for F1 by about +0.01, within noise | `step9_threshold_sensitivity.md` |

**Still open:** the 10- and 5-client data files of the authors were made outside their notebook (our rebuild differs by 5 and 1 validation attacks); the 2025 notebook's private file `clean_wustl1111.csv` is not available; the ECU-IoHT label counts (87,754 *normal* in the 2023 paper, the opposite in our Stage 1 notes) are not yet rechecked.
