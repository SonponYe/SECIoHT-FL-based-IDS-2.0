"""Checks for the post-hoc threshold sensitivity analysis.  Run from our_work/:

    python -m baseline_2023.audit.check_threshold_sensitivity

Reads the analysis outputs and the pre-registered step 9 files (no retraining).  Exit code 1 if any check fails.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys

import numpy as np

from baseline_2023 import evaluate as E
from baseline_2023 import threshold_sensitivity as T

RESULTS: list[bool] = []


def rec(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))


def main() -> int:
    rows = [json.loads(l) for l in T.OUT_JSONL.read_text(encoding="utf8").splitlines()]
    md = T.OUT_MD.read_text(encoding="utf8")
    _, ev, prereg = E.load_step9()
    old_lbl, ext_lbl = "pre-registered grid (0.02-0.98)", "extended grid (to 0.999)"
    old, ext = [r for r in rows if r["grid"] == old_lbl], [r for r in rows if r["grid"] == ext_lbl]

    g = T.GRID_EXT
    rec("extended grid = 0.02-0.95 in steps of 0.01 (94 values) then 0.951-0.999 in steps of 0.001 (49 values), strictly increasing, maximum 0.999",
        len(g) == 143 and bool(np.all(np.diff(g) > 0)) and g[-1] == 0.999 and g[0] == 0.02 and np.allclose(np.diff(g[:94]), 0.01) and np.allclose(np.diff(g[93:]), 0.001),
        f"{len(g)} values, {g[0]}..{g[-1]}")
    rec("its first 94 values are exactly the pre-registered grid's first 94", bool(np.array_equal(g[:94], T.GRID_OLD[:94])), "")
    rec("108 rows = 27 runs x 2 models (primary, secondary) x 2 grids", len(rows) == 108 and len(old) == len(ext) == 54, f"{len(rows)} rows")
    rec("every row is labelled post-hoc and records that the test set was looked at a second time",
        all(r["label"] == T.LABEL and r["test_look"] == "second, post-hoc" for r in rows) and md.startswith(f"# {T.LABEL}"), "")

    # the re-run is the same experiment: the old-grid threshold equals the one logged in step 9
    logged = {(r["n_clients"], r["seed"], r["local_epochs"], r["kind"]): r for r in ev if r["eval_set"] == "test" and r["thr_mode"] == "+thr"}
    rec("old-grid threshold recomputed here equals the logged step 9 threshold for all 54 models",
        all(r["thr"] == logged[(r["n_clients"], r["seed"], r["local_epochs"], r["kind"])]["thr"] for r in old) and all(r["old_grid_recomputed_equals_logged"] for r in rows), "")
    rec("test metrics at the old threshold equal the logged step 9 test metrics (same predictions, so the second scoring is consistent with the first)",
        all(all(r[k] == logged[(r["n_clients"], r["seed"], r["local_epochs"], r["kind"])][k] for k in ("f1", "prec", "rec", "acc", "tp", "fn", "fp", "tn", "rec_spoofing", "rec_data_alteration")) for r in old), "")

    # validation-only tuning
    by = {(r["n_clients"], r["seed"], r["local_epochs"], r["kind"]): r for r in ext}
    rec("extended-grid validation F1 >= old-grid validation F1 for every model (tuned on validation only; the extended grid contains the old one up to 0.95 and a finer one above)",
        all(by[(r["n_clients"], r["seed"], r["local_epochs"], r["kind"])]["val_f1"] >= r["val_f1"] - 1e-12 for r in old), "")
    rec("every extended threshold is within the grid (<= 0.999)", all(r["thr"] <= 0.999 for r in ext), f"max {max(r['thr'] for r in ext):.3f}")

    # nothing from step 9 was changed
    m = re.search(r"`step9_eval.jsonl` ([0-9a-f]{16})\.\.\., `step9_preregistration.md` ([0-9a-f]{16})\.\.\.", md)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()[:16]
    rec("step 9 result and pre-registration files are byte-identical to when the analysis ran (SHA-256 recorded in the report)",
        bool(m) and m.group(1) == sha(E.EVAL) and m.group(2) == sha(E.PREREG_MD), f"eval {sha(E.EVAL)}, prereg {sha(E.PREREG_MD)}")
    rec("the report says the headline and the pre-registered results are unchanged, and that this is not a result",
        "unchanged" in md and "sensitivity table, not a result" in md, "")
    rec("the headline setting in the report is the pre-registered one", f"HEADLINE setting (local_epochs {prereg['chosen_local_epochs']})" in md, f"local_epochs {prereg['chosen_local_epochs']}")

    bad = RESULTS.count(False)
    print(f"\n{len(RESULTS) - bad}/{len(RESULTS)} checks passed" + (f"  ({bad} FAILED)" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
