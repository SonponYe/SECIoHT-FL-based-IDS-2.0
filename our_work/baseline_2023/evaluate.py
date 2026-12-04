"""baseline_2023 / step 9 - EVALUATION of the federated 2023 DNN (FedAvg + server Adam, no DP).

The order of events is fixed in code so the test set cannot influence any decision:

  PHASE 1  train every configuration; only training and VALIDATION data are used.  Logged to step9_train.jsonl.
  PHASE 2  write the PRE-REGISTRATION (step9_preregistration.json/.md): the primary result is the best-validation-AUC
           round, the headline local-epochs setting is chosen by mean validation AUC, and it is named - all BEFORE any
           test score exists.  Its SHA-256 is stored in every test row.
  PHASE 3  score the honest test set.  Each run scores its test set exactly ONCE (one-shot guard), both checkpoints at
           once: PRIMARY = best-validation-AUC round, SECONDARY = final round (round 100).  The F1-maximising
           threshold of each model is chosen on the VALIDATION set only.

What is evaluated
  honest, local_epochs 1/3/5, 15/10/5 clients, seeds 0-2: primary + secondary, at threshold 0.5 and at the tuned
      threshold, on the held-out test set.  Only the validation-chosen local_epochs is the HEADLINE; local_epochs=1 (the
      authors') is the reference; the rest are reported for completeness.
  as_published (local_epochs 1): final round, threshold 0.5, on the pooled per-client validation slices, exactly as the
      authors report (that set is their only evaluation set; the test set is not involved).

Run (from our_work/):   python -m baseline_2023.evaluate         (about 15-25 minutes on 3 worker processes)
"""
from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from baseline_2023.fedtrain import ROUNDS, TABLE_III, federated_train
from baseline_2023.fl2023 import OneShotTest, load_central, make_model
from baseline_2023.pipeline import build
from baseline_2023.training import predict_proba_2023
from stages.s6_evaluation.metrics import best_threshold, metrics
from stages.s6_evaluation.reporting import log_row

RESULTS_DIR = Path(__file__).resolve().parent / "results"
TRAIN = RESULTS_DIR / "step9_train.jsonl"          # PHASE 1 (validation only)
EVAL = RESULTS_DIR / "step9_eval.jsonl"            # PHASE 3 (test results + as_published validation results)
PREREG_JSON = RESULTS_DIR / "step9_preregistration.json"
PREREG_MD = RESULTS_DIR / "step9_preregistration.md"
REPORT = RESULTS_DIR / "step9_report.md"
LOCAL_EPOCHS_GRID, CLIENTS, SEEDS, REFERENCE_LE = (1, 3, 5), (15, 10, 5), (0, 1, 2), 1
TRACK, STAGE = "baseline-2023", "B4"
KINDS = {"primary": "best-validation-AUC round (PRIMARY)", "secondary": "final round 100 (SECONDARY)"}


# ------------------------------------------------------------------------------------------------ PHASE 1: train
def train_job(job: tuple) -> dict:
    """Train ONE configuration (runs in a worker process).  Uses train + validation data only; the test arrays that
    build() returns for honest are never read here.  Returns what later phases need."""
    mode, k, seed, le = job
    t0 = time.perf_counter()
    d = build(mode, k, seed=seed)
    fit = federated_train(d["clients"], d["X_val"], d["y_val"], seed=seed, local_epochs=le)
    model = make_model(len(d["feature_names"]))
    probs = {}
    for tag, state in (("best", fit["best_state"]), ("final", fit["final_state"])):
        model.load_state_dict(state)
        probs[tag] = predict_proba_2023(model, d["X_val"])
    h = fit["history"]
    return {"job": job, "states": {"best": fit["best_state"], "final": fit["final_state"]}, "val_probs": probs,
            "y_val": d["y_val"], "cat_val": d["cat_val"], "history": h, "n_inputs": len(d["feature_names"]),
            "row": {"track": TRACK, "stage": "B4-train", "mode": mode, "n_clients": k, "seed": seed, "local_epochs": le,
                    "rounds": fit["rounds"], "n_inputs": len(d["feature_names"]), "client_sizes": fit["client_sizes"],
                    "examples_per_round": h["examples"][0], "batches_per_round": h["batches"][0],
                    "client_optimizer_builds": fit["client_optimizer_builds"],
                    "train_loss_first": h["train_loss"][0], "train_loss_last": h["train_loss"][-1],
                    "best_round": fit["best_round"], "best_val_auc": fit["best_val_auc"], "final_val_auc": h["val_auc"][-1],
                    "final_val_acc": h["val_acc"][-1], "final_val_prec": h["val_prec"][-1], "final_val_rec": h["val_rec"][-1],
                    "final_val_loss": h["val_loss"][-1], "val_rows": int(len(d["y_val"])), "val_attacks": int(d["y_val"].sum()),
                    "train_seconds": round(fit["train_seconds"], 3), "wall_seconds": round(time.perf_counter() - t0, 1),
                    "test_used": False}}


def train_all(jobs: list, workers: int = 3) -> dict:
    out, t0 = {}, time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(train_job, j): j for j in jobs}
        for n, f in enumerate(as_completed(futs), 1):
            r = f.result()
            out[r["job"]] = r
            w = r["row"]
            print(f"[phase 1 {n:2d}/{len(jobs)}] {w['mode']:12s} {w['n_clients']:2d} clients seed {w['seed']} local_epochs {w['local_epochs']}: "
                  f"best round {w['best_round']:3d} val AUC {w['best_val_auc']:.4f} (final {w['final_val_auc']:.4f}) "
                  f"| loss {w['train_loss_first']:.3f} -> {w['train_loss_last']:.3f} | {w['wall_seconds']:.0f}s "
                  f"| elapsed {time.perf_counter() - t0:.0f}s", flush=True)
    return out


# ------------------------------------------------------------------------------------------------ PHASE 2: pre-registration
def selection_table(train_rows: list[dict]) -> pd.DataFrame:
    """Mean VALIDATION AUC per local_epochs over the 9 honest runs (3 client counts x 3 seeds)."""
    df = pd.DataFrame([r for r in train_rows if r["mode"] == "honest"])
    return df.groupby("local_epochs").agg(runs=("seed", "size"), mean_val_auc_primary=("best_val_auc", "mean"),
                                          mean_val_auc_final_round=("final_val_auc", "mean")).reset_index()


def choose_local_epochs(table: pd.DataFrame) -> int:
    """Highest mean validation AUC of the PRIMARY model (rounded to 6 d.p. to avoid float noise); ties -> fewer epochs."""
    t = table.assign(score=table["mean_val_auc_primary"].round(6)).sort_values(["score", "local_epochs"], ascending=[False, True])
    return int(t.iloc[0]["local_epochs"])


def preregistration_text(table: pd.DataFrame, chosen: int, run_id: str, written_at: str) -> str:
    lines = [f"# Step 9 - decisions fixed BEFORE any test set is scored", "",
             f"Written {written_at} (run `{run_id}`). At this moment no honest test set has been scored; every number below is a validation number.", "",
             "1. **Honest, PRIMARY result = the best-validation-AUC round**: for each run, the round (1-100) whose model has the highest validation AUC "
             "(first such round on ties). Selected on validation only. **SECONDARY = the final-round (round 100) model.** Both are scored on the test set.",
             "2. **as_published** = the final-round model at threshold 0.5 on the pooled per-client validation slices, as the authors report. It never touches the test set.",
             "3. **Threshold**: for each honest model, the F1-maximising threshold on the VALIDATION set (grid 0.02-0.98, step 0.01). Results are shown at 0.5 and at that threshold.",
             f"4. **Local epochs**: honest is trained with {list(LOCAL_EPOCHS_GRID)} local epochs per round. **Rule**: the HEADLINE setting is the one with the highest "
             f"mean validation AUC of the primary model over the 9 runs (15/10/5 clients x seeds 0-2); ties go to fewer local epochs. "
             f"`local_epochs = {REFERENCE_LE}` is what the authors used and is always reported as the REFERENCE.",
             "5. Each run's test set is scored **exactly once** (one-shot guard; both checkpoints in that single call). Settings that are not the headline are still scored once per run "
             "but are reported as non-headline.", "",
             "## Validation AUC by local epochs (the only evidence used for the choice)", "",
             "| local epochs | runs | mean val AUC, primary (best round) | mean val AUC, final round |", "|---|---|---|---|"]
    for _, r in table.iterrows():
        mark = " **<- chosen**" if int(r.local_epochs) == chosen else ""
        lines.append(f"| {int(r.local_epochs)}{mark} | {int(r.runs)} | {r.mean_val_auc_primary:.4f} | {r.mean_val_auc_final_round:.4f} |")
    lines += ["", f"**CHOSEN HEADLINE SETTING: local_epochs = {chosen}** (chosen before any test score was computed)."]
    return "\n".join(lines) + "\n"


def write_preregistration(train_rows: list[dict], run_id: str) -> dict:
    table = selection_table(train_rows)
    chosen = choose_local_epochs(table)
    written_at = datetime.now().isoformat(timespec="seconds")
    md = preregistration_text(table, chosen, run_id, written_at)
    PREREG_MD.write_text(md, encoding="utf8")
    sha = hashlib.sha256(md.encode("utf8")).hexdigest()
    reg = {"run_id": run_id, "written_at": written_at, "written_at_epoch": time.time(), "primary_rule": "best_validation_auc_round",
           "secondary": "final_round_100", "as_published_rule": "final round, threshold 0.5, pooled validation slices",
           "local_epochs_grid": list(LOCAL_EPOCHS_GRID), "reference_local_epochs": REFERENCE_LE, "chosen_local_epochs": chosen,
           "selection_table": table.to_dict("records"), "sha256_of_md": sha, "test_scored_before_this": False}
    PREREG_JSON.write_text(json.dumps(reg, indent=1), encoding="utf8")
    return reg


# ------------------------------------------------------------------------------------------------ PHASE 3: evaluate
class OneShotMulti(OneShotTest):
    """Test inputs reachable only through score_all(), callable ONCE per run: it scores all given checkpoints in that one call."""

    def score_all(self, models: dict) -> dict:
        self.calls += 1
        if self.calls > 1:
            raise RuntimeError("the test set may be scored only once")
        return {name: predict_proba_2023(m, self._X) for name, m in models.items()}


def _type_recall(pred: np.ndarray, cat: np.ndarray) -> dict:
    return {"rec_spoofing": float(pred[cat == "Spoofing"].mean()), "rec_data_alteration": float(pred[cat == "Data Alteration"].mean()),
            "n_spoofing": int((cat == "Spoofing").sum()), "n_data_alteration": int((cat == "Data Alteration").sum())}


def score_honest(res: dict, data: dict, prereg: dict, run_id: str) -> list[dict]:
    """PHASE 3 for one honest run: threshold tuned on validation, the test set scored once, 4 rows (2 models x 2 thresholds)."""
    _, k, seed, le = res["job"]
    guard = OneShotMulti(data["X_test"], data["y_test"], data["cat_test"])
    models = {}
    for tag, name in (("best", "primary"), ("final", "secondary")):
        m = make_model(res["n_inputs"])
        m.load_state_dict(res["states"][tag])
        models[name] = m
    thr = {name: best_threshold(res["y_val"], res["val_probs"][tag]) for tag, name in (("best", "primary"), ("final", "secondary"))}
    probs = guard.score_all(models)                                  # <- the ONE look at the test set for this run
    scored_at = time.time()
    h = res["history"]
    rows = []
    for name in ("primary", "secondary"):
        tag = "best" if name == "primary" else "final"
        val_auc = float(h["val_auc"][res["row"]["best_round"] - 1]) if name == "primary" else float(h["val_auc"][-1])
        for mode_, t in (("@0.5", 0.5), ("+thr", thr[name][0])):
            m = metrics(data["y_test"], probs[name], t)
            rows.append({"track": TRACK, "stage": STAGE, "group": "Federated (no DP)", "protocol": "honest", "mode": "honest", "eval_set": "test",
                         "kind": name, "n_clients": k, "seed": seed, "local_epochs": le, "thr_mode": mode_, "val_f1": round(float(thr[name][1]), 4),
                         "val_auc": val_auc, "round_used": res["row"]["best_round"] if name == "primary" else ROUNDS, **m,
                         **_type_recall(probs[name] >= t, data["cat_test"]), "majority_acc": float(max(data["y_test"].mean(), 1 - data["y_test"].mean())),
                         "test_calls": guard.calls, "test_hash": guard.fingerprint, "scored_at": scored_at,
                         "prereg_sha256": prereg["sha256_of_md"], "is_headline_setting": le == prereg["chosen_local_epochs"], "run_id": run_id})
    return rows


def evaluate_as_published(res: dict, run_id: str) -> dict:
    """as_published, as the authors do it: final round, threshold 0.5, pooled validation slices.  No test set involved."""
    _, k, seed, le = res["job"]
    y, p, cat = res["y_val"], res["val_probs"]["final"], res["cat_val"]
    m = metrics(y, p, 0.5)
    return {"track": TRACK, "stage": STAGE, "group": "Federated (no DP)", "protocol": "as_published", "mode": "as_published",
            "eval_set": "pooled_validation", "kind": "final_round", "n_clients": k, "seed": seed, "local_epochs": le, "thr_mode": "@0.5",
            "round_used": ROUNDS, **m, **_type_recall(p >= 0.5, cat), "majority_acc": float(max(y.mean(), 1 - y.mean())), "test_calls": 0,
            "run_id": run_id}


def run_step9(write: bool = True, workers: int = 3, jobs: list | None = None) -> dict:
    """Run all three phases.  jobs=None is the full grid (27 honest + 9 as_published runs); a shorter list is for smoke tests."""
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    jobs = jobs or ([("honest", k, s, le) for le in sorted(LOCAL_EPOCHS_GRID, reverse=True) for k in CLIENTS for s in SEEDS] +
                    [("as_published", k, s, REFERENCE_LE) for k in CLIENTS for s in SEEDS])
    results = train_all(jobs, workers)                                                  # PHASE 1: no test data used
    train_rows = [results[j]["row"] for j in jobs]
    if write:
        RESULTS_DIR.mkdir(exist_ok=True)
        for w in train_rows:
            log_row(TRAIN, {**w, "run_id": run_id})
    prereg = write_preregistration(train_rows, run_id) if write else {
        "chosen_local_epochs": choose_local_epochs(selection_table(train_rows)), "sha256_of_md": "not-written", "written_at_epoch": time.time()}
    print(f"\nPHASE 2: pre-registration written. CHOSEN headline local_epochs = {prereg['chosen_local_epochs']} "
          f"(selection used validation AUC only). Only now is the test set scored.\n", flush=True)
    eval_rows, data_cache = [], {}
    for j in jobs:                                                                      # PHASE 3
        mode, k, seed, le = j
        if mode == "as_published":
            eval_rows.append(evaluate_as_published(results[j], run_id))
            continue
        if (k, seed) not in data_cache:
            data_cache[(k, seed)] = build("honest", k, seed=seed)                       # test arrays are first USED here
        eval_rows += score_honest(results[j], data_cache[(k, seed)], prereg, run_id)
    print(f"phase 3 done: {len(eval_rows)} evaluation rows", flush=True)
    if write:
        for r in eval_rows:
            log_row(EVAL, r)
        REPORT.write_text(report_markdown(eval_rows, prereg, run_id), encoding="utf8")
    return {"run_id": run_id, "train_rows": train_rows, "eval_rows": eval_rows, "prereg": prereg, "results": results}


def load_step9() -> tuple[list[dict], list[dict], dict]:
    """(training rows, evaluation rows, pre-registration) of the latest run."""
    if not EVAL.exists():
        raise FileNotFoundError("no results yet: run `python -m baseline_2023.evaluate` from our_work/")
    rd = lambda p: [json.loads(l) for l in p.read_text(encoding="utf8").splitlines() if l.strip()]
    ev = rd(EVAL)
    rid = max(r["run_id"] for r in ev)
    return [r for r in rd(TRAIN) if r["run_id"] == rid], [r for r in ev if r["run_id"] == rid], json.loads(PREREG_JSON.read_text(encoding="utf8"))


# ------------------------------------------------------------------------------------------------ report
COLS = [("acc", "accuracy"), ("prec", "precision"), ("rec", "recall"), ("f1", "F1"), ("macro_f1", "macro-F1"), ("rec_normal", "normal recall"),
        ("auc", "AUC"), ("rec_spoofing", "recall Spoofing"), ("rec_data_alteration", "recall Data Alteration")]


def _ms(v, pct: bool = False) -> str:
    v = np.asarray(v, dtype=float) * (100 if pct else 1)
    f = "{:.2f}" if pct else "{:.3f}"
    return (f + " ± " + f).format(v.mean(), v.std(ddof=1)) if len(v) > 1 else f.format(v.mean())


def _metric_table(rows: list[dict], with_all: bool = True) -> list[str]:
    out = ["| clients | " + " | ".join(l for _, l in COLS) + " | threshold |", "|---|" + "---|" * (len(COLS) + 1)]
    groups = [(str(k), [r for r in rows if r["n_clients"] == k]) for k in sorted({r["n_clients"] for r in rows}, reverse=True)]
    if with_all:
        groups.append(("all 9 runs", rows))
    for name, g in groups:
        out.append(f"| {name} | " + " | ".join(_ms([r[c] for r in g]) for c, _ in COLS) + f" | {_ms([r['thr'] for r in g])} |")
    return out


def report_markdown(eval_rows: list[dict], prereg: dict, run_id: str) -> str:
    le = prereg["chosen_local_epochs"]
    test = [r for r in eval_rows if r["eval_set"] == "test"]
    sel = lambda kind, mode, l: [r for r in test if r["kind"] == kind and r["thr_mode"] == mode and r["local_epochs"] == l]
    r0 = test[0]
    out = [f"# Step 9 - evaluation of the federated 2023 DNN (FedAvg + server Adam, no DP)", "", f"Run `{run_id}`. Mean ± sample std over seeds 0-2.", "",
           "## 1. Decisions fixed before any test set was scored", "", PREREG_MD.read_text(encoding="utf8").split("\n", 2)[2].strip() if PREREG_MD.exists() else "", "",
           f"Test set: {r0['tp'] + r0['tn'] + r0['fp'] + r0['fn']} rows, {r0['tp'] + r0['fn']} attacks ({r0['n_spoofing']} Spoofing + {r0['n_data_alteration']} Data Alteration). "
           f"**Always-predict-normal accuracy: {r0['majority_acc']:.4f}.** Every honest run scored the test set exactly once ({sorted({r['test_calls'] for r in test})} call).", ""]
    ap = [r for r in eval_rows if r["mode"] == "as_published"]
    out += ["## 2. as_published: the authors' protocol", "", "Final round, threshold 0.5, pooled per-client validation slices (the authors' only evaluation set). Accuracy / precision / recall in %.", "",
            "| clients | val rows / attacks | always-normal acc | accuracy % | precision % | recall % | AUC | recall Spoofing % | recall Data Alteration % | paper Table III (acc / prec / rec %) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for k in sorted({r["n_clients"] for r in ap}, reverse=True):
        g = [r for r in ap if r["n_clients"] == k]
        n = g[0]["tp"] + g[0]["tn"] + g[0]["fp"] + g[0]["fn"]
        a, p, rc = TABLE_III[k]
        out.append(f"| {k} | {n} / {g[0]['tp'] + g[0]['fn']} | {g[0]['majority_acc']:.4f} | {_ms([r['acc'] for r in g], True)} | {_ms([r['prec'] for r in g], True)} | {_ms([r['rec'] for r in g], True)} | "
                   f"{_ms([r['auc'] for r in g])} | {_ms([r['rec_spoofing'] for r in g], True)} | {_ms([r['rec_data_alteration'] for r in g], True)} | {a:.2f} / {p:.2f} / {rc:.2f} |")
    out += ["", f"## 3. Honest, HEADLINE: local_epochs = {le}, PRIMARY model (best-validation-AUC round), test set", ""]
    for mode, title in (("+thr", "Validation-tuned threshold"), ("@0.5", "Threshold 0.5")):
        out += [f"**{title}**", ""] + _metric_table(sel("primary", mode, le)) + [""]
    out += [f"## 4. Honest, SECONDARY: local_epochs = {le}, final-round model, test set", ""]
    for mode, title in (("+thr", "Validation-tuned threshold"), ("@0.5", "Threshold 0.5")):
        out += [f"**{title}**", ""] + _metric_table(sel("secondary", mode, le)) + [""]
    try:
        c, _ = load_central()
        cen = [r for r in c if r["thr_mode"] == "+thr"]
        out += ["## 5. Comparison with the central DNN (step 7)", "",
                f"Central: one model trained on all the data, same test set, tuned threshold. Federated = headline (local_epochs {le}), primary, tuned threshold.", "",
                "| setting | F1 | recall | precision | AUC | recall Spoofing | recall Data Alteration |", "|---|---|---|---|---|---|---|",
                f"| central DNN (step 7) | {_ms([r['f1'] for r in cen])} | {_ms([r['rec'] for r in cen])} | {_ms([r['prec'] for r in cen])} | {_ms([r['auc'] for r in cen])} | {_ms([r['rec_spoofing'] for r in cen])} | {_ms([r['rec_data_alteration'] for r in cen])} |"]
        for k in sorted(CLIENTS, reverse=True):
            g = [r for r in sel("primary", "+thr", le) if r["n_clients"] == k]
            out.append(f"| federated, {k} clients | {_ms([r['f1'] for r in g])} | {_ms([r['rec'] for r in g])} | {_ms([r['prec'] for r in g])} | {_ms([r['auc'] for r in g])} | {_ms([r['rec_spoofing'] for r in g])} | {_ms([r['rec_data_alteration'] for r in g])} |")
        out.append("")
    except FileNotFoundError:
        pass
    out += ["## 6. Other local-epochs settings (NOT the headline; test scores shown for completeness), primary model, tuned threshold", "",
            "| local epochs | role | F1 | recall | precision | AUC | recall Spoofing | recall Data Alteration |", "|---|---|---|---|---|---|---|---|"]
    for l in LOCAL_EPOCHS_GRID:
        g = sel("primary", "+thr", l)
        role = ("HEADLINE" if l == le else "") + (" + authors' setting (reference)" if l == REFERENCE_LE else "")
        out.append(f"| {l} | {role.strip(' +') or 'not selected'} | {_ms([r['f1'] for r in g])} | {_ms([r['rec'] for r in g])} | {_ms([r['prec'] for r in g])} | {_ms([r['auc'] for r in g])} | {_ms([r['rec_spoofing'] for r in g])} | {_ms([r['rec_data_alteration'] for r in g])} |")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    run_step9()
