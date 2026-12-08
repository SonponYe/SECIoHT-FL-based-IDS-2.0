"""spoofing/operating_point/check_operating_point - checks the analysis code.  Run (from our_work/): python -m spoofing.operating_point.check_operating_point

  1. far_threshold on a toy example: at most floor(rate*n0) normals flagged, never above the rate;
  2. bursts() on a toy layout: runs, positions, the cut-at-start flag;
  3. onset_stats() on a hand-made flag vector;
  4. on the stored scores: realised VALIDATION false-alarm rate <= the target for every model and rate;
  5. F1-tuned recall recomputed from the stored scores equals the logged dp.jsonl number (so the scores are the logged models').
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUR_WORK = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(OUR_WORK))

from spoofing.data import load_clean, make_protocol  # noqa: E402
from spoofing.followup.features import BLOCK_PROTOCOLS  # noqa: E402
from spoofing.operating_point.analysis import RATES, bursts, far_threshold, onset_stats, part_a_cell, LOGGED  # noqa: E402
from spoofing.operating_point.scores import CONFIGS, SCORES, key  # noqa: E402
from stages.s6_evaluation.metrics import best_threshold  # noqa: E402

FAILS = []


def check(c, m):
    print(("PASS " if c else "FAIL ") + m)
    if not c:
        FAILS.append(m)


def main():
    rng = np.random.RandomState(0)
    p = rng.rand(1000)
    norm = np.ones(1000, bool)
    for r in (0.01, 0.05, 0.10):
        t = far_threshold(p, norm, r)
        check(int((p > t).sum()) <= int(np.floor(r * 1000)) and int((p > t).sum()) >= int(np.floor(r * 1000)) - 1, f"far_threshold rate {r}: {int((p > t).sum())} of 1000 flagged (target <= {int(np.floor(r * 1000))})")
    p2 = np.concatenate([np.full(500, 0.9), rng.rand(500)]); n2 = np.arange(1000) >= 0
    check(int((p2 > far_threshold(p2, n2, 0.05)).sum()) <= 50, "far_threshold with heavy ties never exceeds the budget")

    toy = np.array(["Spoofing"] * 3 + ["normal"] + ["Spoofing"] * 5, dtype=object)
    tr = bursts(toy, np.arange(1, 9), "Spoofing")           # test rows 1..8: first run is rows 1-2 (cut: row 0 is Spoofing outside), second rows 4-8
    check(len(tr) == 2 and tr[0]["cut_start"] and not tr[1]["cut_start"] and list(tr[0]["idx"]) == [0, 1] and list(tr[1]["idx"]) == [3, 4, 5, 6, 7], "bursts(): two runs, only the first is cut at the start, indices right")
    flag = np.zeros(8, bool)
    flag[[4, 5, 7]] = True                                    # second burst (test idx 3..7): flagged at burst positions 2, 3, 5
    st = onset_stats(flag, [tr[1]])
    check(st["median_first"] == 2 and st["detected"] == 1.0 and abs(st["recall_1-3"] - 2 / 3) < 1e-12 and abs(st["recall_4-10"] - 1 / 2) < 1e-12 and np.isnan(st["recall_11+"]),
          f"onset_stats: first flagged at position 2, recall rows 1-3 = 2/3, rows 4-10 = 1/2, rows 11+ empty (got {st['median_first']}, {st['recall_1-3']:.3f}, {st['recall_4-10']:.3f})")

    sc = np.load(SCORES)
    clean = load_clean()
    logged = pd.DataFrame([json.loads(l) for l in LOGGED.read_text(encoding="utf8").splitlines()])
    ok_far, ok_rec, n = True, True, 0
    for proto in BLOCK_PROTOCOLS:
        sp = make_protocol(proto, clean.y)
        cva, cte = clean.cat[sp["val"]], clean.cat[sp["test"]]
        for config in CONFIGS:
            for dp in (False, True):
                for seed in (0, 1, 2):
                    pv, pt = sc[key(config, proto, seed, dp, "val")], sc[key(config, proto, seed, dp, "test")]
                    for r in RATES:
                        ok_far &= part_a_cell(pv, pt, cva, cte, r)["val_far"] <= r + 1e-12
                    thr, _ = best_threshold((cva != "normal").astype(int), pv)
                    o = logged[(logged.config == config) & (logged.protocol == proto) & (logged.seed == seed) & (logged.dp == dp)].iloc[0]
                    ok_rec &= abs((pt >= thr)[cte == "Spoofing"].mean() - o["rec_spoof_tuned"]) < 1e-12 and abs((pt >= thr)[cte == "Data Alteration"].mean() - o["rec_da_tuned"]) < 1e-12
                    n += 1
    check(ok_far, f"validation false-alarm rate <= target for all {n} models x 3 rates")
    check(ok_rec, f"F1-tuned Spoofing / Data Alteration recall recomputed from the stored scores equals dp.jsonl for all {n} models")
    print("\nALL CHECKS PASSED" if not FAILS else f"\n{len(FAILS)} CHECK(S) FAILED")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
