# spoofing/ - is the Spoofing score on the random split real?

A verification study, not an improvement attempt. Question: gradient boosting catches 75-85 % of Spoofing on our random stratified split. Is that signal that generalises, or an effect of the public file's row order (attacks come in bursts of ~24 consecutive rows, and a random split puts a burst's rows on both sides)?

| file | what it is |
|---|---|
| `PREREGISTRATION.md` | protocols, models, metrics, ablations and reading rules, committed before any result existed (its SHA-256 is stored in every result row) |
| `data.py` | cleaned data in file order, the five protocols (`a_random`, `b_time`, `c10/c20/c40_blocks`), the seven feature ablations |
| `run_study.py` | the study: 2 models x 5 protocols x 7 ablations x 3 tasks x 3 seeds (resumable) |
| `descriptive.py` | file layout, neighbour rate with a shuffled control, `SrcAddr`/`SrcMac` crosstab |
| `report.py` | builds `results/summary.md` and applies reading rules R1-R3 |
| `check_study.py` | checks the machinery (partitions, `a_random` == the honest split, DNN path == step-7 code on one thread, GBT determinism) |
| `results/` | `study.jsonl` (630 rows), `descriptive.{json,md}`, `summary.md` |

Run from `our_work/`: `python -m spoofing.check_study`, `python -m spoofing.run_study`, `python -m spoofing.descriptive`, `python -m spoofing.report`.

Read `results/summary.md` for the numbers. Headline: Spoofing-vs-normal AUC falls from 0.98 (GBT) / 0.89 (DNN) on the random split to 0.49-0.63 under every time or block split, while Data Alteration stays at 0.99-1.00 under all of them.

## followup/

Second study (block splits as the primary evaluation): the network-feature signal, past-window features, identifier flags, and the DP step. Pre-registration: `followup/PREREGISTRATION.md`; numbers: `followup/results/summary.md`. Run from `our_work/`: `python -m spoofing.followup.check_followup`, `run_followup`, `importance`, `dp_run`, `report_followup`.
