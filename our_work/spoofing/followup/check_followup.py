"""spoofing/followup/check_followup - checks the follow-up machinery.  Run (from our_work/): python -m spoofing.followup.check_followup

  1. every configuration has the expected number of columns and never contains Sport or Temp;
  2. window features equal a brute-force computation from the previous k rows of the same block (current row excluded);
  3. no look-ahead: replacing every row after position p with random values leaves the features of rows <= p unchanged;
  4. the first row of every block has NaN windows and nothing else does; windows never cross a block boundary;
  5. ID1 / ID2 behave as described in the pre-registration (ID2 == the attack label; ID1 is 1 for every row after the first attack row);
  6. configuration `net` reproduces the first study's `network_no_Sport` numbers exactly (GBT and DNN, c20_blocks, seed 0).
"""
from __future__ import annotations

import dataclasses
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

OUR_WORK = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(OUR_WORK))
warnings.filterwarnings("ignore")

from spoofing.data import load_clean  # noqa: E402
from spoofing.followup.features import (CONFIGS, KS, WINDOW_COLS, FeatureBank, block_of_row, window_features)  # noqa: E402
from spoofing.followup.run_followup import prereg_sha, run_job  # noqa: E402

FAILS = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


def main():
    clean = load_clean()
    bank = FeatureBank(clean)
    expected = {"net": 27, "x34": 34}
    for k in KS:
        expected.update({f"W{k}": 18, f"net+W{k}": 45, f"x34+W{k}": 52, f"ID1+net+W{k}": 46})
    expected.update({"ID1": 1, "ID2": 1, "ID2+net+W10": 46})
    check(set(expected) == set(CONFIGS), "the 17 configurations of the pre-registration")
    check(all(bank.config(c, 20).shape[1] == n for c, n in expected.items()), "column counts: " + ", ".join(f"{c}={n}" for c, n in expected.items()))
    check(all(not {"Sport", "Temp"} & set(bank.config(c, 20).columns) for c in CONFIGS), "no configuration contains Sport or Temp")

    K, k = 20, 10
    W = window_features(clean, K, k)
    block = block_of_row(clean.n, K)
    rng = np.random.RandomState(0)
    ok = True
    for i in rng.choice(clean.n, size=300, replace=False):
        b0 = np.where(block == block[i])[0][0]
        lo = max(b0, i - k)
        for c in WINDOW_COLS[:3]:
            past = clean.X[c].to_numpy(float)[lo:i]
            if len(past) == 0:
                ok &= np.isnan(W[f"{c}__mean{k}"].iloc[i])
            else:
                ok &= np.isclose(W[f"{c}__mean{k}"].iloc[i], past.mean(), rtol=1e-9, atol=1e-9) and np.isclose(W[f"{c}__std{k}"].iloc[i], past.std(ddof=0), rtol=1e-4, atol=1e-6)
    check(bool(ok), "window mean/std equal a brute-force computation from the previous k rows of the same block (300 random rows; std to 1e-4 relative, pandas' rolling std is accurate to ~1e-6)")

    p = 8000
    clean2 = dataclasses.replace(clean, X=clean.X.copy())
    for c in WINDOW_COLS:
        clean2.X.iloc[p + 1:, clean2.X.columns.get_loc(c)] = rng.normal(size=clean.n - p - 1) * 1e6
    W2 = window_features(clean2, K, k)
    check(W.iloc[:p + 1].equals(W2.iloc[:p + 1]) and not W.iloc[p + 1:].equals(W2.iloc[p + 1:]),
          f"no look-ahead: rewriting every row after position {p} leaves the features of rows 0..{p} unchanged")

    first = np.array([np.where(block == b)[0][0] for b in range(K)])
    nan_rows = np.where(W.isna().any(axis=1))[0]
    check(np.array_equal(nan_rows, first), f"NaN windows only on the first row of each of the {K} blocks ({len(nan_rows)} rows)")
    second = first + 1
    c0 = WINDOW_COLS[0]
    check(np.allclose(W[f"{c0}__mean{k}"].iloc[second].to_numpy(), clean.X[c0].to_numpy(float)[first]) and np.allclose(W[f"{c0}__std{k}"].iloc[second], 0),
          "second row of a block: mean = the first row's value, std = 0 (nothing from the previous block)")

    ids = bank.ids()
    check(bool((ids["ID2"].to_numpy() == clean.y).all()), "ID2 equals the attack label exactly")
    fa = int(np.where(clean.y == 1)[0][0])
    check(int(ids["ID1"].iloc[:fa].sum()) == 0 and bool((ids["ID1"].iloc[fa:] == 1).all()),
          f"ID1 is 0 before the first attack row ({fa}) and 1 for ~every row after it, normal or not (share overall {ids['ID1'].mean():.3f}, normal {ids['ID1'][clean.cat == 'normal'].mean():.3f})")

    sha = prereg_sha()
    old = pd.DataFrame([json.loads(l) for l in open(OUR_WORK / "spoofing/results/study.jsonl", encoding="utf8")])
    for model in ("gbt", "dnn"):
        new = next(r for r in run_job(("c20_blocks", "net", model, 0), sha) if r["task"] == "spoof")
        ref = old[(old.protocol == "c20_blocks") & (old.ablation == "network_no_Sport") & (old.model == model) & (old.seed == 0) & (old.task == "spoof")].iloc[0]
        check(new["auc"] == ref["auc"] and all(new[f"{x}_tuned"] == ref[f"{x}_tuned"] for x in ("tp", "tn", "fp", "fn")),
              f"`net` reproduces the first study's network_no_Sport ({model}, c20_blocks, seed 0): AUC {new['auc']:.6f} vs {ref['auc']:.6f}")
    print("\nALL CHECKS PASSED" if not FAILS else f"\n{len(FAILS)} CHECK(S) FAILED")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
