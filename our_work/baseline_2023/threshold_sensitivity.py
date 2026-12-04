"""baseline_2023 / step 9 - POST-HOC THRESHOLD SENSITIVITY (not part of the pre-registered step 9 result).

Why.  Step 9 tuned the decision threshold on validation with the shared grid 0.02-0.98 (step 0.01).  Many tuned thresholds
landed on the edge of that grid (e.g. 0.980 for the final-round models), so the F1-maximiser may lie beyond it.  This analysis
re-tunes every threshold on VALIDATION with an EXTENDED grid: 0.02-0.95 (step 0.01) then 0.951-0.999 (step 0.001), and shows
what changes.

What it is NOT.  It does not replace, overwrite or re-select anything from step 9: the pre-registered grid, the headline setting
(local_epochs chosen by validation AUC) and every step 9 file stay as they are.  Nothing here may be used to pick a setting.
To report test numbers at the new thresholds the test set must be scored again, so this is a second, post-hoc look at the test
set; it is labelled as such in every row and in the report.

How.  Step 9 stored no validation predictions, so the 27 honest configurations are re-trained (training is bit-reproducible;
step 9 verified that).  The old-grid threshold recomputed here must equal the logged step 9 threshold for every model, which
confirms the re-run is the same experiment before anything new is reported.

Run (from our_work/):   python -m baseline_2023.threshold_sensitivity
"""
from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from baseline_2023 import evaluate as E
from baseline_2023.fl2023 import make_model
from baseline_2023.pipeline import build
from stages.s6_evaluation.metrics import best_threshold, metrics

OUT_JSONL = E.RESULTS_DIR / "step9_threshold_sensitivity.jsonl"
OUT_MD = E.RESULTS_DIR / "step9_threshold_sensitivity.md"
GRID_OLD = np.linspace(0.02, 0.98, 97)                                    # exactly what stages.best_threshold searched
GRID_EXT = np.concatenate([GRID_OLD[:94], np.round(np.arange(951, 1000) / 1000, 3)])   # 0.02..0.95 step .01, then 0.951..0.999 step .001
LABEL = "POST-HOC SENSITIVITY ANALYSIS - not part of the pre-registered step 9 result"


def best_on_grid(y: np.ndarray, p: np.ndarray, grid: np.ndarray) -> tuple[float, float]:
    """F1-maximising threshold on `grid` (validation data only).  Same arithmetic and tie rule as stages.best_threshold:
    the first (smallest) threshold wins ties."""
    best_t, best_f = 0.5, -1.0
    for t in grid:
        f = metrics(y, p, float(t))["f1"]
        if f > best_f:
            best_t, best_f = float(t), f
    return best_t, best_f


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def analyse(res: dict, data: dict, logged: dict, run_id: str) -> list[dict]:
    """One honest run: old-grid vs extended-grid threshold per model, validated against the logged step 9 threshold, then a
    second (post-hoc) scoring of the test set at both."""
    _, k, seed, le = res["job"]
    guard = E.OneShotMulti(data["X_test"], data["y_test"], data["cat_test"])
    models = {}
    for tag, name in (("best", "primary"), ("final", "secondary")):
        m = make_model(res["n_inputs"])
        m.load_state_dict(res["states"][tag])
        models[name] = m
    probs = guard.score_all(models)                                            # second look at the test set (post-hoc)
    rows = []
    for tag, name in (("best", "primary"), ("final", "secondary")):
        pv, y = res["val_probs"][tag], res["y_val"]
        t_old, f_old = best_on_grid(y, pv, GRID_OLD)
        t_ext, f_ext = best_on_grid(y, pv, GRID_EXT)
        ref = logged[(k, seed, le, name)]
        pred_cat = data["cat_test"]
        for grid_name, t, vf in (("pre-registered grid (0.02-0.98)", t_old, f_old), ("extended grid (to 0.999)", t_ext, f_ext)):
            m = metrics(data["y_test"], probs[name], t)
            pr = probs[name] >= t
            rows.append({"label": LABEL, "test_look": "second, post-hoc", "kind": name, "n_clients": k, "seed": seed, "local_epochs": le,
                         "grid": grid_name, "thr": t, "val_f1": vf, "logged_step9_thr": ref["thr"], "logged_step9_val_f1": ref["val_f1"],
                         "old_grid_recomputed_equals_logged": bool(t_old == ref["thr"]), **{kk: m[kk] for kk in ("acc", "prec", "rec", "f1", "macro_f1", "rec_normal", "auc", "tp", "tn", "fp", "fn")},
                         "rec_spoofing": float(pr[pred_cat == "Spoofing"].mean()), "rec_data_alteration": float(pr[pred_cat == "Data Alteration"].mean()),
                         "is_headline_setting": le == 5, "run_id": run_id})
    return rows


def _ms(v) -> str:
    v = np.asarray(v, dtype=float)
    return f"{v.mean():.3f} ± {v.std(ddof=1):.3f}"


def report(rows: list[dict], prereg: dict, shas: dict, run_id: str) -> str:
    df = pd.DataFrame(rows)
    le = prereg["chosen_local_epochs"]
    old_lbl, ext_lbl = "pre-registered grid (0.02-0.98)", "extended grid (to 0.999)"
    out = [f"# {LABEL}", "", f"Run `{run_id}`. **This is a sensitivity table, not a result.** The pre-registered step 9 results and the headline (local_epochs = {le}, primary model, pre-registered grid) are unchanged; "
           "nothing here may be used to choose a setting.", "",
           "**What was varied:** only the decision-threshold grid. Old: 0.02-0.98 in steps of 0.01. Extended: 0.02-0.95 in steps of 0.01, then 0.951-0.999 in steps of 0.001. Thresholds are tuned on the VALIDATION set only (F1-maximising, smallest threshold on ties).", "",
           "**Test-set note:** step 9 scored the test set once per run. To report test numbers at the new thresholds it had to be scored a **second time** (post-hoc). Both thresholds are scored in that one extra pass, so old-grid and extended-grid numbers come from the same predictions.", "",
           "**Integrity:** the old-grid threshold recomputed here equals the logged step 9 threshold for "
           f"{int(df[df.grid == old_lbl].old_grid_recomputed_equals_logged.sum())} of {int((df.grid == old_lbl).sum())} models, so the re-run is the same experiment. SHA-256 of the step 9 files at analysis time: "
           f"`step9_eval.jsonl` {shas['eval'][:16]}..., `step9_preregistration.md` {shas['prereg'][:16]}... (unchanged).", ""]
    # how often did the old grid bind?
    out += ["## 1. Did the old grid limit the threshold?", "", "| model | runs | old threshold at the grid edge (>= 0.97) | extended grid chose a different threshold | extended threshold above 0.98 | mean validation F1 old -> extended |", "|---|---|---|---|---|---|"]
    for kind in ("primary", "secondary"):
        o, e = df[(df.kind == kind) & (df.grid == old_lbl)].reset_index(drop=True), df[(df.kind == kind) & (df.grid == ext_lbl)].reset_index(drop=True)
        out.append(f"| {kind} | {len(o)} | {int((o.thr >= 0.97).sum())} | {int((o.thr != e.thr).sum())} | {int((e.thr > 0.98).sum())} | {o.val_f1.mean():.4f} -> {e.val_f1.mean():.4f} |")
    out.append("")
    # headline setting tables
    for kind, title in (("primary", f"HEADLINE setting (local_epochs {le}), PRIMARY model"), ("secondary", f"local_epochs {le}, SECONDARY model (final round)")):
        out += [f"## {2 if kind == 'primary' else 3}. {title}: test metrics at the validation-tuned threshold, old grid vs extended grid", "",
                "| clients | grid | threshold | F1 | precision | recall | recall Spoofing | recall Data Alteration | AUC |", "|---|---|---|---|---|---|---|---|---|"]
        for k in ("15", "10", "5", "all 9 runs"):
            for g in (old_lbl, ext_lbl):
                sub = df[(df.kind == kind) & (df.local_epochs == le) & (df.grid == g)]
                if k != "all 9 runs":
                    sub = sub[sub.n_clients == int(k)]
                out.append(f"| {k} | {g} | {_ms(sub.thr)} | {_ms(sub.f1)} | {_ms(sub.prec)} | {_ms(sub.rec)} | {_ms(sub.rec_spoofing)} | {_ms(sub.rec_data_alteration)} | {_ms(sub.auc)} |")
        out.append("")
    out += ["## 4. All local-epochs settings, PRIMARY model, all 9 runs per row (test F1 at the tuned threshold)", "", "| local epochs | old grid F1 | extended grid F1 | change (mean paired difference ± std) |", "|---|---|---|---|"]
    for l in E.LOCAL_EPOCHS_GRID:
        o = df[(df.kind == "primary") & (df.local_epochs == l) & (df.grid == old_lbl)].sort_values(["n_clients", "seed"])
        e = df[(df.kind == "primary") & (df.local_epochs == l) & (df.grid == ext_lbl)].sort_values(["n_clients", "seed"])
        d = e.f1.values - o.f1.values
        out.append(f"| {l}{' (headline)' if l == le else ''} | {_ms(o.f1)} | {_ms(e.f1)} | {d.mean():+.4f} ± {d.std(ddof=1):.4f} |")
    return "\n".join(out) + "\n"


def main():
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    _, ev, prereg = E.load_step9()
    shas = {"eval": sha256(E.EVAL), "prereg": sha256(E.PREREG_MD)}
    logged = {(r["n_clients"], r["seed"], r["local_epochs"], r["kind"]): r for r in ev if r["eval_set"] == "test" and r["thr_mode"] == "+thr"}
    jobs = [("honest", k, s, le) for le in sorted(E.LOCAL_EPOCHS_GRID, reverse=True) for k in E.CLIENTS for s in E.SEEDS]
    t0 = time.perf_counter()
    results = E.train_all(jobs, workers=3)
    rows, cache = [], {}
    for j in jobs:
        _, k, seed, _ = j
        if (k, seed) not in cache:
            cache[(k, seed)] = build("honest", k, seed=seed)
        rows += analyse(results[j], cache[(k, seed)], logged, run_id)
    with open(OUT_JSONL, "w", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r, default=float) + "\n")
    OUT_MD.write_text(report(rows, prereg, shas, run_id), encoding="utf8")
    assert sha256(E.EVAL) == shas["eval"] and sha256(E.PREREG_MD) == shas["prereg"], "a step 9 file changed during the analysis"
    print(f"done in {time.perf_counter() - t0:.0f}s; step 9 files unchanged")
    print(OUT_MD.read_text(encoding="utf8"))


if __name__ == "__main__":
    main()
