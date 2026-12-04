"""Checks for step 9 (evaluation of the federated 2023 DNN).  Run from our_work/:

    python -m baseline_2023.audit.check_step9

Verifies the LOGGED results of the latest `python -m baseline_2023.evaluate` run, then re-trains three configurations
from scratch and checks that the logged rows are reproduced bit-for-bit (this re-scores the test set for those three runs
inside the check only; nothing is written).  The pass criteria were fixed before the results existed and are never
adjusted to pass.  [INFO] lines are report-only.  Exit code 1 if any check fails.
"""
from __future__ import annotations

import hashlib
import math
import sys

import numpy as np
import pandas as pd

from baseline_2023 import evaluate as E
from baseline_2023.fedtrain import load_federated
from baseline_2023.fl2023 import load_central
from baseline_2023.pipeline import build
from stages.s6_evaluation.metrics import best_threshold

RESULTS: list[bool] = []


def rec(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))


def info(name: str, detail: str) -> None:
    print(f"[INFO] {name}: {detail}")


def main() -> int:
    train, ev, prereg = E.load_step9()
    test = [r for r in ev if r["eval_set"] == "test"]
    asp = [r for r in ev if r["mode"] == "as_published"]
    chosen = prereg["chosen_local_epochs"]

    # ------------------------------------------------------------------ pre-registration comes first, and is not edited
    md = E.PREREG_MD.read_text(encoding="utf8")
    sha = hashlib.sha256(md.encode("utf8")).hexdigest()
    rec("pre-registration file unchanged since test scoring (its SHA-256 is stored in every test row)",
        sha == prereg["sha256_of_md"] and {r["prereg_sha256"] for r in test} == {sha}, f"sha256 {sha[:16]}...")
    first_score = min(r["scored_at"] for r in test)
    rec("pre-registration was written BEFORE the first test score", prereg["written_at_epoch"] < first_score,
        f"written {prereg['written_at']}, first test score {first_score - prereg['written_at_epoch']:.1f}s later")
    rec("pre-registration states: PRIMARY = best-validation-AUC round, SECONDARY = final round, as_published = final round at 0.5, and names the chosen setting",
        all(t in md for t in ("best-validation-AUC round", "PRIMARY", "SECONDARY", "as_published", "threshold 0.5", f"CHOSEN HEADLINE SETTING: local_epochs = {chosen}")), f"chosen local_epochs = {chosen}")
    report = E.REPORT.read_text(encoding="utf8")
    rec("report puts the pre-registration BEFORE any test-score table",
        report.index("## 1. Decisions fixed before any test set was scored") < report.index("## 3. Honest, HEADLINE") and f"CHOSEN HEADLINE SETTING: local_epochs = {chosen}" in report, "")

    # ------------------------------------------------------------------ the choice is reproducible from validation numbers only
    honest_tr = pd.DataFrame([r for r in train if r["mode"] == "honest"])
    means = honest_tr.groupby("local_epochs")["best_val_auc"].mean().round(6)
    best = sorted(means.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    rec("chosen local_epochs = argmax of mean validation AUC of the primary model over the 9 runs (ties -> fewer epochs), recomputed from the training log",
        int(best) == chosen and len(honest_tr) == 27, f"mean val AUC {dict((int(k), float(v)) for k, v in means.items())}")
    rec("training log holds validation numbers only (no test columns, test_used False)",
        not any(("test" in k and k != "test_used") for r in train for k in r) and not any(r["test_used"] for r in train), "")
    rec("headline flag marks exactly the chosen setting", all(r["is_headline_setting"] == (r["local_epochs"] == chosen) for r in test), "")

    # ------------------------------------------------------------------ test-set discipline
    runs = {(r["n_clients"], r["seed"], r["local_epochs"]) for r in test}
    rec("27 honest runs (3 local-epoch settings x 15/10/5 clients x seeds 0-2), 4 rows each (2 models x 2 thresholds) = 108", len(runs) == 27 and len(test) == 108, f"{len(runs)} runs, {len(test)} rows")
    rec("each honest run scored the test set exactly ONCE (test_calls == 1, one scoring time per run)",
        all(r["test_calls"] == 1 for r in test) and all(len({x["scored_at"] for x in test if (x["n_clients"], x["seed"], x["local_epochs"]) == k}) == 1 for k in runs), "")
    rec("as_published: 9 rows, evaluated on the pooled validation slices, the test set was not used",
        len(asp) == 9 and all(r["eval_set"] == "pooled_validation" and r["test_calls"] == 0 and r["thr_mode"] == "@0.5" and r["round_used"] == 100 for r in asp), "")
    hashes = {r["test_hash"] for r in test}
    rec("the test set is identical in all 27 runs and is the SAME test set as the central DNN (hash)",
        len(hashes) == 1 and hashes == {r["test_hash"] for r in load_central()[0]}, f"{sorted(hashes)}")
    rec("majority-class accuracy of the test set is about 0.875", all(abs(r["majority_acc"] - 0.875) < 0.005 for r in test), f"{test[0]['majority_acc']:.4f}")
    rec("each test row is internally consistent: 409 attacks / 2,854 normals, accuracy from the confusion matrix, per-type recalls combine to the overall recall",
        all(r["tp"] + r["fn"] == 409 and r["tn"] + r["fp"] == 2854 and abs(r["acc"] - (r["tp"] + r["tn"]) / 3263) < 1e-12 and
            abs((r["rec_spoofing"] * r["n_spoofing"] + r["rec_data_alteration"] * r["n_data_alteration"]) / 409 - r["rec"]) < 1e-9 and (r["n_spoofing"], r["n_data_alteration"]) == (199, 210) for r in test), "")
    rec("every model has both 0.5 and a validation-tuned threshold in (0, 1) with its validation F1 logged",
        all(0 < r["thr"] < 1 and r["val_f1"] > 0 for r in test if r["thr_mode"] == "+thr") and all(r["thr"] == 0.5 for r in test if r["thr_mode"] == "@0.5"), "")

    # ------------------------------------------------------------------ local-epochs mechanics (all 36 training runs)
    rec("training settings: 100 rounds, one client optimizer per client per round, inputs 36 (honest) / 35 (as_published)",
        all(r["rounds"] == 100 and r["client_optimizer_builds"] == r["n_clients"] * 100 and r["n_inputs"] == (36 if r["mode"] == "honest" else 35) for r in train) and len(train) == 36, f"{len(train)} runs")
    rec("examples and batches per round scale with local epochs (examples = epochs x rows, batches = epochs x sum(ceil(rows/1024)))",
        all(r["examples_per_round"] == r["local_epochs"] * sum(r["client_sizes"]) and r["batches_per_round"] == r["local_epochs"] * sum(math.ceil(n / 1024) for n in r["client_sizes"]) for r in train),
        f"e.g. local_epochs 5, 5 clients: {next(r['examples_per_round'] for r in train if r['mode'] == 'honest' and r['local_epochs'] == 5 and r['n_clients'] == 5)} examples")
    rec("training loss fell in every run (round 100 < round 1)", all(r["train_loss_last"] < r["train_loss_first"] for r in train),
        f"largest final/first ratio {max(r['train_loss_last'] / r['train_loss_first'] for r in train):.2f}")
    rec("honest: best validation AUC > 0.9 in all 27 runs", all(r["best_val_auc"] > 0.9 for r in train if r["mode"] == "honest"),
        f"min {min(r['best_val_auc'] for r in train if r['mode'] == 'honest'):.4f}")

    # ------------------------------------------------------------------ cross-check with step 8 (the fedtrain fix must not change local_epochs = 1)
    s8, _ = load_federated()
    s8 = {(r["mode"], r["n_clients"], r["seed"]): r for r in s8}
    keys = ("best_round", "best_val_auc", "final_val_auc", "final_val_acc", "final_val_prec", "final_val_rec", "train_loss_first", "train_loss_last")
    same = [(r["mode"], r["n_clients"], r["seed"]) for r in train if r["local_epochs"] == 1 and all(r[k] == s8[(r["mode"], r["n_clients"], r["seed"])][k] for k in keys)]
    n1 = sum(r["local_epochs"] == 1 for r in train)
    rec("local_epochs = 1 reproduces the logged STEP-8 runs exactly (9 honest + 9 as_published; the optimizer/loss fix changed nothing at 1 epoch)", len(same) == n1 == 18, f"{len(same)} of {n1} runs identical")
    rec("as_published step-9 rows equal the step-8 final-round validation metrics at 0.5 (accuracy, precision, recall)",
        all(r["acc"] == s8[("as_published", r["n_clients"], r["seed"])]["final_val_acc"] and r["prec"] == s8[("as_published", r["n_clients"], r["seed"])]["final_val_prec"] and
            r["rec"] == s8[("as_published", r["n_clients"], r["seed"])]["final_val_rec"] for r in asp), "")

    # ------------------------------------------------------------------ central comparison number
    cen = [r for r in load_central()[0] if r["thr_mode"] == "+thr"]
    cf1 = np.mean([r["f1"] for r in cen])
    rec("central DNN reference F1 (tuned threshold) is 0.721 and appears in the report", round(float(cf1), 3) == 0.721 and f"{cf1:.3f}" in report, f"{cf1:.4f}")

    # ------------------------------------------------------------------ reproduction by re-training three runs
    logged = {(r["n_clients"], r["seed"], r["local_epochs"], r["kind"], r["thr_mode"]): r for r in test}
    skip = {"scored_at", "run_id"}
    for job in (("honest", 15, 0, 1), ("honest", 5, 0, 5), ("honest", 10, 2, 3)):
        res = E.train_job(job)
        _, k, seed, le = job
        data = build("honest", k, seed=seed)
        new_rows = E.score_honest(res, data, prereg, "check")
        diffs = [kk for r in new_rows for kk, v in r.items() if kk not in skip and kk != "round_used" and logged[(k, seed, le, r["kind"], r["thr_mode"])][kk] != v]
        rec(f"re-training {job[0]} {k} clients seed {seed} local_epochs {le} reproduces its 4 logged test rows bit-for-bit", not diffs and len(new_rows) == 4, f"differing fields: {sorted(set(diffs)) or 'none'}")
        h = res["history"]
        first_best = int(np.argmax(h["val_auc"])) + 1
        rec(f"  ...its primary model is the FIRST round with the highest validation AUC (round {res['row']['best_round']}); the secondary is round 100",
            res["row"]["best_round"] == first_best and h["val_auc"][first_best - 1] == max(h["val_auc"]), f"val AUC {max(h['val_auc']):.4f}")
        thr_ok = all(best_threshold(res["y_val"], res["val_probs"][t])[0] == next(r["thr"] for r in new_rows if r["kind"] == n and r["thr_mode"] == "+thr")
                     for t, n in (("best", "primary"), ("final", "secondary")))
        rec("  ...each tuned threshold is the F1-maximiser on the VALIDATION probabilities (recomputed)", thr_ok, "")

    # ------------------------------------------------------------------ report-only: the headline numbers
    h = [r for r in test if r["kind"] == "primary" and r["thr_mode"] == "+thr" and r["local_epochs"] == chosen]
    info("headline (primary, tuned threshold) mean F1 over all 9 runs", f"{np.mean([r['f1'] for r in h]):.3f}  (central DNN {cf1:.3f})")

    bad = RESULTS.count(False)
    print(f"\n{len(RESULTS) - bad}/{len(RESULTS)} checks passed" + (f"  ({bad} FAILED)" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
