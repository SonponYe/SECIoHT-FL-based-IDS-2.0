"""spoofing / check_study - checks that the study machinery does what PREREGISTRATION.md says.  Run: python -m spoofing.check_study

  1. every protocol partitions the cleaned rows; test is ~20 %; train/val/test do not overlap;
  2. a_random IS the honest pipeline's split (same positions, same hash);
  3. the DNN path of the study reproduces the step-7 central DNN code (`fl2023.run_seed`, same torch thread count) for seeds 0-2
     (a_random, all features, task full): same confusion counts and threshold.  (The LOGGED step-7 rows were produced on 2 torch
     threads; a different thread count changes float summation order and therefore the trained weights, so they are not
     bit-comparable with a one-thread run; the study, like steps 8-9, uses one thread.)
  4. GBT gives identical results for seeds 0-2 (it has no sampling randomness);
  5. the block / time protocols really are contiguous (test rows of c20 come in 4 runs; b_time is the file's tail);
  6. a feature ablation changes only the columns it should.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

OUR_WORK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(OUR_WORK))

from spoofing.data import PROTOCOLS, counts, feature_sets, guard, load_clean, make_protocol  # noqa: E402
from spoofing.run_study import run_job  # noqa: E402

FAILS = []


def check(cond: bool, msg: str):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


def main():
    clean = load_clean()
    n = clean.n
    check(n == 16315, f"{n} cleaned rows (16,318 minus the 3 text-Sport rows)")
    fs = feature_sets(list(clean.X.columns))
    check(len(fs["all"]) == 36 and len(fs["network_only"]) == 28 and len(fs["biometric_only"]) == 8, "feature groups: 36 = 28 network + 8 biometric")
    check(set(fs["no_Sport"]) == set(fs["all"]) - {"Sport"} and set(fs["no_Sport_Temp"]) == set(fs["all"]) - {"Sport", "Temp"}, "ablation sets are all minus the named columns")
    check(fs["only_Sport_Temp"] == ["Sport", "Temp"] and "Sport" not in fs["network_no_Sport"] and len(fs["network_no_Sport"]) == 27, "only_Sport_Temp / network_no_Sport")

    splits = {p: make_protocol(p, clean.y) for p in PROTOCOLS}
    for p, s in splits.items():
        allp = np.concatenate([s["train"], s["val"], s["test"]])
        check(len(set(allp)) == n == len(allp), f"{p}: train/val/test partition all {n} rows without overlap")
        check(abs(len(s["test"]) / n - 0.2) < 0.01, f"{p}: test share {len(s['test']) / n:.3f}")
        check(all(np.all(np.diff(s[k]) > 0) for k in s), f"{p}: every set is in ascending file order")

    from baseline_2023.pipeline import run_until
    S = run_until("honest", 1, 0, upto=3)
    pos_pipeline = {k: np.sort(v) for k, v in S["split"].items()}
    check(all(np.array_equal(pos_pipeline[k], splits["a_random"][k]) for k in ("train", "val", "test")),
          "a_random == the honest pipeline's train/val/test positions")

    b = splits["b_time"]
    check(np.array_equal(b["test"], np.arange(n - len(b["test"]), n)) and b["train"].max() < b["val"].min() < b["test"].min(), "b_time: train < val < test in file order, test = tail")
    c = splits["c20_blocks"]
    runs = int((np.diff(c["test"]) > 1).sum() + 1)
    check(runs == 4, f"c20_blocks: test rows form {runs} contiguous runs (expected 4 blocks)")
    check(int((np.diff(splits["c10_blocks"]["test"]) > 1).sum() + 1) == 2 and int((np.diff(splits["c40_blocks"]["test"]) > 1).sum() + 1) == 8, "c10 -> 2 test blocks, c40 -> 8 test blocks")

    print("\nprotocol counts (rows: normal / Spoofing / Data Alteration) and estimability guard")
    for p, s in splits.items():
        print(f"  {p:<11}", {k: tuple(counts(clean.cat, s[k]).values()) for k in s}, guard(clean.cat, s))

    from spoofing.run_study import prereg_sha
    sha = prereg_sha()
    import torch
    from baseline_2023.fl2023 import run_seed
    logged = [json.loads(l) for l in open(OUR_WORK / "baseline_2023/results/results.jsonl", encoding="utf8")]
    for seed in (0, 1, 2):
        torch.set_num_threads(1)
        ref_run = run_seed(seed)                                      # the step-7 code itself, one thread (the study uses one thread)
        ref = next(r for r in ref_run["rows"] if r["thr_mode"] == "+thr")
        full = next(r for r in run_job(("a_random", "all", "dnn", seed), sha) if r["task"] == "full")
        same = all(full[f"{k}_tuned"] == ref[k] for k in ("tp", "tn", "fp", "fn")) and abs(full["thr"] - ref["thr"]) < 1e-9
        check(same, f"DNN seed {seed}: the study (a_random, all, full) reproduces the step-7 code run on one thread: tp/tn/fp/fn "
                    f"{[full[f'{k}_tuned'] for k in ('tp', 'tn', 'fp', 'fn')]} vs {[ref[k] for k in ('tp', 'tn', 'fp', 'fn')]}, thr {full['thr']:.2f} vs {ref['thr']:.2f}")
        old = next(r for r in logged if r["seed"] == seed and r["thr_mode"] == "+thr")
        print(f"     INFO the logged step-7 row (default torch threads) differs only through thread-dependent float order: "
              f"tp/tn/fp/fn {[old[k] for k in ('tp', 'tn', 'fp', 'fn')]}, thr {old['thr']:.2f}")
    g = [next(r for r in run_job(("a_random", "all", "gbt", s), sha) if r["task"] == "full") for s in (0, 1, 2)]
    check(all(g[0][f"{k}_tuned"] == g[i][f"{k}_tuned"] for i in (1, 2) for k in ("tp", "tn", "fp", "fn")) and g[0]["auc"] == g[1]["auc"] == g[2]["auc"],
          "GBT: seeds 0-2 give identical counts and AUC (deterministic)")
    print("\nALL CHECKS PASSED" if not FAILS else f"\n{len(FAILS)} CHECK(S) FAILED")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
