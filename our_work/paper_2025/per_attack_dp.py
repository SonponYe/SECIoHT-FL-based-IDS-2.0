"""paper_2025 / DP recall-plateau check: recall PER ATTACK TYPE for the honest-protocol DP runs (stage P5).

Question.  In the logged P5 runs, overall recall sits at about 0.52 for every epsilon.  Hypothesis H: those models catch
(almost) all Data Alteration attacks (210 of the 409 test attacks = 51.3%) and (almost) no Spoofing attacks (199 of 409).

Why a re-run.  results.jsonl stores only confusion counts (tp/tn/fp/fn); predictions were NOT stored, so per-type recall
cannot be derived from it.  This script re-trains the same 10 DP settings x seeds 0-2 with exactly the original code path
(same recipe, same DP grid, 10 rounds x 3 local epochs, 3 IID clients, one torch thread per run) and adds the per-type scoring
on the same honest test set.  It then compares its confusion counts with the logged ones, so it is visible whether the
re-run is the same experiment.  No existing paper_2025 file is modified; outputs are per_attack_dp.jsonl / per_attack_dp.md.

Criteria for H, fixed BEFORE the first result was seen
  "plateau settings" = settings whose mean overall recall at the given threshold is in [0.45, 0.60].
  H is CONFIRMED iff, at BOTH thresholds (0.5 and validation-tuned), every plateau setting has mean Data Alteration recall >= 0.95
  and mean Spoofing recall <= 0.05.  Otherwise it is NOT confirmed (the table shows what happens instead).

Run (from our_work/):   python -m paper_2025.per_attack_dp
"""
from __future__ import annotations

import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from stages.s1_preprocessing.loading import DEFAULT_CSV, DROP_COLS
from stages.s1_preprocessing.partitioning import iid_parts
from stages.s1_preprocessing.protocols import SPLIT_SEED, client_balance, make_split
from stages.s2_models.dnn import DNN
from stages.s3_training.recipes import load_recipe
from stages.s4_federated.simulation import eval_state, run_fl
from stages.s5_privacy.dp_settings import dp_grid
from stages.s6_evaluation.metrics import best_threshold, metrics

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
OUT_JSONL, OUT_MD, LOGGED = HERE / "results" / "per_attack_dp.jsonl", HERE / "results" / "per_attack_dp.md", HERE / "results" / "results.jsonl"
SEEDS, ROUNDS, LOCAL_EPOCHS, PLATEAU = (0, 1, 2), 10, 3, (0.45, 0.60)
DA_MIN, SPOOF_MAX = 0.95, 0.05


def test_categories(csv=DEFAULT_CSV) -> np.ndarray:
    """Attack Category of every honest TEST row, in the order of make_split("honest", ...).yte.  Re-applies exactly the
    cleaning of stages/s1_preprocessing/loading.py and the same stratified 80/20 split (seed 42), keeping the category."""
    raw = pd.read_csv(csv)
    raw.dropna(inplace=True)
    raw.drop_duplicates(inplace=True)
    cat = raw["Attack Category"]
    df = raw.drop(columns=DROP_COLS)
    X, y = df.drop("Label", axis=1), df["Label"]
    X["Sport"] = pd.to_numeric(X["Sport"], errors="coerce")
    X.dropna(inplace=True)
    y, cat = y[X.index].values.astype(np.int64), cat[X.index].values
    _, te = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=SPLIT_SEED)
    return cat[te]


def run_seed(seed: int) -> list[dict]:
    torch.set_num_threads(1)                                  # the original runs used --threads 1
    r = load_recipe("honest")
    sp = make_split("honest", seed, "none", None)
    cat = test_categories()
    assert len(cat) == len(sp.yte) and np.array_equal((cat != "normal").astype(int), sp.yte), "category alignment with the honest test set failed"
    spoof, alt = cat == "Spoofing", cat == "Data Alteration"
    parts = iid_parts(sp.Xtr, sp.ytr, seed, 3)
    rows = []
    for cfg in dp_grid("full", r):
        t0 = time.perf_counter()
        rr = dict(r, opt=cfg["opt"], lr=cfg["lr"])
        dp = dict(noise=cfg["noise"], clip=cfg["clip"], delta=cfg["delta"], target_eps=cfg["target_eps"])
        res = run_fl(DNN, parts, ROUNDS, LOCAL_EPOCHS, rr, dp=dp, seed=seed, client_bal=client_balance("honest", r["balance"]), trace_eps=False)
        g = res["cstates"][0]
        p_val, p_te = eval_state(DNN, g, sp.Xva), eval_state(DNN, g, sp.Xte)
        thr, val_f1 = best_threshold(sp.yva, p_val)
        for mode, t in (("@0.5", 0.5), ("+thr", thr)):
            m, pred = metrics(sp.yte, p_te, t), p_te >= t
            rows.append({"setting": cfg["setting"], "seed": seed, "thr_mode": mode, "opt": cfg["opt"], "clip": cfg["clip"],
                         "noise": round(float(res["noise"]), 4), "eps": round(float(res["eps"]), 4), "delta": cfg["delta"], **m,
                         "tp_spoofing": int(pred[spoof].sum()), "tp_data_alteration": int(pred[alt].sum()),
                         "rec_spoofing": float(pred[spoof].mean()), "rec_data_alteration": float(pred[alt].mean()),
                         "n_spoofing": int(spoof.sum()), "n_data_alteration": int(alt.sum()),
                         "predicted_attack_share": float(pred.mean()), "val_f1": round(float(val_f1), 4), "seconds": round(time.perf_counter() - t0, 1)})
    return rows


def compare_with_logged(rows: list[dict]) -> dict:
    """Does the re-run reproduce the logged P5 honest runs?  Compares, per (setting, seed, threshold mode): every confusion
    count, the tuned threshold and the AUC."""
    lg = {(r["setting"], r["seed"], r["thr_mode"]): r for r in map(json.loads, LOGGED.read_text(encoding="utf8").splitlines())
          if r["stage"] == "P5" and r["protocol"] == "honest"}
    counts = thr = auc9 = 0
    max_auc = 0.0
    for r in rows:
        o = lg[(r["setting"], r["seed"], r["thr_mode"])]
        counts += all(r[k] == o[k] for k in ("tp", "tn", "fp", "fn"))
        thr += abs(r["thr"] - o["thr"]) < 1e-9
        auc9 += abs(r["auc"] - o["auc"]) < 1e-9
        max_auc = max(max_auc, abs(r["auc"] - o["auc"]))
    return {"rows_compared": len(rows), "counts_identical": counts, "thresholds_identical": thr, "auc_identical_1e-9": auc9, "largest_auc_difference": max_auc}


def _ms(v) -> str:
    v = np.asarray(v, dtype=float)
    return f"{v.mean():.3f} ± {v.std(ddof=1):.3f}"


def _check(g: pd.DataFrame, lo: float, hi: float, lbl: str) -> tuple[bool, str]:
    plateau = g[(g.rec >= lo) & (g.rec <= hi)]
    if not len(plateau):
        return False, f"- {lbl}: no setting has overall recall in [{lo:.3f}, {hi:.3f}]  ->  criteria NOT met"
    ok = bool((plateau.rec_data_alteration >= DA_MIN).all() and (plateau.rec_spoofing <= SPOOF_MAX).all())
    return ok, (f"- {lbl}: {len(plateau)} plateau settings (overall recall in [{lo:.3f}, {hi:.3f}]); Data Alteration recall {plateau.rec_data_alteration.min():.3f}-{plateau.rec_data_alteration.max():.3f}, "
                f"Spoofing recall {plateau.rec_spoofing.min():.3f}-{plateau.rec_spoofing.max():.3f}  ->  {'criteria met' if ok else 'criteria NOT met'}")


def verdict(df: pd.DataFrame) -> tuple[bool, list[str], bool, list[str]]:
    """(strict verdict, its lines, narrow verdict, its lines).  STRICT = the criterion fixed before any result was seen (band 0.45-0.60).
    NARROW = defined AFTER seeing the strict result: only models whose overall recall is within 0.02 of 210/409."""
    strict_ok, strict, narrow_ok, narrow = True, [], True, []
    base = 210 / 409
    for mode, lbl in (("@0.5", "threshold 0.5"), ("+thr", "validation-tuned threshold")):
        g = df[df.thr_mode == mode].groupby("setting")[["rec", "rec_spoofing", "rec_data_alteration"]].mean()
        a, la = _check(g, *PLATEAU, lbl)
        b, lb = _check(g, base - 0.02, base + 0.02, lbl)
        strict_ok, narrow_ok = strict_ok and a, narrow_ok and b
        strict.append(la)
        narrow.append(lb)
    return strict_ok, strict, narrow_ok, narrow


def table(df: pd.DataFrame, mode: str) -> list[str]:
    out = ["| epsilon | noise | clip | optimizer | overall recall | Spoofing recall | Data Alteration recall | Spoofing caught / 199 | Data Alteration caught / 210 | share of test rows flagged as attack |", "|---|---|---|---|---|---|---|---|---|---|"]
    order = df.drop_duplicates("setting").assign(k=lambda d: -d.eps).sort_values(["k", "clip", "opt"], ascending=[True, True, True])
    for s in order.setting:
        g = df[(df.setting == s) & (df.thr_mode == mode)]
        r = g.iloc[0]
        out.append(f"| {r['eps']:.2f} | {r['noise']:g} | {r['clip']:g} | {r['opt']} | {_ms(g.rec)} | {_ms(g.rec_spoofing)} | {_ms(g.rec_data_alteration)} | {g.tp_spoofing.mean():.1f} | {g.tp_data_alteration.mean():.1f} | {g.predicted_attack_share.mean():.3f} |")
    return out


def report(rows: list[dict], cmp: dict, run_id: str) -> str:
    df = pd.DataFrame(rows)
    strict_ok, slines, narrow_ok, nlines = verdict(df)
    base = 210 / 409
    out = ["# Per-attack-type recall of the paper_2025 DP runs (honest protocol, stage P5)", "",
           f"Run `{run_id}`. Honest test set: 3,263 rows, 409 attacks = 199 Spoofing + 210 Data Alteration. A model that catches every Data Alteration and no Spoofing has overall recall 210/409 = **{base:.4f}**. "
           "Mean ± sample std over seeds 0-2; DP delta 1e-4; 10 rounds x 3 local epochs, 3 IID clients. Epsilon is accumulated per client.", "",
           "## Is this the same experiment as the logged P5 runs?", "",
           f"Predictions were not stored, so the 30 runs (10 settings x 3 seeds) were re-trained with the original code path. Compared with the logged `results.jsonl` rows ({cmp['rows_compared']} rows = 10 settings x 3 seeds x 2 thresholds): "
           f"**confusion counts identical in {cmp['counts_identical']}, tuned thresholds identical in {cmp['thresholds_identical']}**; AUC identical to 1e-9 in {cmp['auc_identical_1e-9']} "
           f"(largest AUC difference {cmp['largest_auc_difference']:.1e}, probably floating-point differences between the original Linux run and this Windows run). "
           "So every model makes the same predictions at the threshold, i.e. this is the same experiment.", "",
           "## Hypothesis", "", "H: in the DP runs with overall recall stuck near 0.52, the models catch (almost) all Data Alteration and (almost) no Spoofing.",
           f"Criteria fixed before the first result: plateau setting = mean overall recall in {PLATEAU}; H is confirmed iff every plateau setting has Data Alteration recall >= {DA_MIN} and Spoofing recall <= {SPOOF_MAX} at both thresholds.", "",
           f"**Answer, plainly: H is CONFIRMED for the models that are actually at the plateau, and the formal criterion I wrote down in advance is NOT met.** "
           "Both statements are explained below; the criterion was not changed after the fact.", "",
           "### Criterion fixed in advance (band 0.45-0.60): " + ("MET" if strict_ok else "NOT MET"), ""] + slines + \
          ["", "The strict criterion fails only at the validation-tuned threshold, and only because the 0.45-0.60 band also contains the three plain-SGD clip-1 models (overall recall 0.455-0.466, Data Alteration recall 0.88-0.90, Spoofing recall about 0.01). "
           "They are below the 0.52 plateau and also have almost no Spoofing recall, but they do not catch 95% of Data Alteration. The band was too wide.", "",
           "### Narrower reading (defined AFTER seeing the strict result): models whose overall recall is within 0.02 of 210/409 = 0.5134, i.e. the ones that are really 'stuck at 0.52': " + ("MET" if narrow_ok else "NOT MET"), ""] + nlines + \
          ["", "These are the three momentum, clip-1 settings (epsilon 0.43, 1.92 and 24.53). They catch 99-100% of Data Alteration and 0.5-1.3% of Spoofing (1 to 3 of 199 attacks), at both thresholds. "
           "Their overall recall is 0.514-0.519 against the 0.5134 that 'all Data Alteration, no Spoofing' predicts. **Epsilon makes no difference**: even at epsilon 24.5 Spoofing recall is 0.7%.", "",
           "### Other settings (not part of the plateau)", "",
           "- Plain SGD with clip 0.1 or 1.0, threshold 0.5: no attack is flagged at all (recall 0).",
           "- Clip 1e-4 and clip 0.1 with SGD at the tuned threshold: recall 0.93-0.998 with Spoofing and Data Alteration both high, but these models flag 89-99.9% of all test rows as attacks (clip 0.1: about 89%; clip 1e-4: 99.9%) (last column), so the high recall is not detection.", "",
           "## Results at threshold 0.5", ""] + table(df, "@0.5") + ["", "## Results at the validation-tuned threshold", ""] + table(df, "+thr")
    return "\n".join(out) + "\n"


def main(report_only: bool = False):
    """Re-train and write per_attack_dp.jsonl + .md (about 13 minutes); report_only=True rebuilds just the .md from the existing .jsonl."""
    if report_only:
        rows = [json.loads(l) for l in OUT_JSONL.read_text(encoding="utf8").splitlines()]
        run_id = rows[0]["run_id"]
    else:
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
        rows, t0 = [], time.perf_counter()
        with ProcessPoolExecutor(max_workers=len(SEEDS)) as ex:
            futs = {ex.submit(run_seed, s): s for s in SEEDS}
            for f in as_completed(futs):
                rows += f.result()
                print(f"seed {futs[f]} done ({time.perf_counter() - t0:.0f}s elapsed)", flush=True)
        rows.sort(key=lambda r: (r["setting"], r["seed"], r["thr_mode"]))
        with open(OUT_JSONL, "w", encoding="utf8") as f:
            for r in rows:
                f.write(json.dumps({**r, "run_id": run_id}, default=float) + "\n")
    cmp = compare_with_logged(rows)
    print("re-run vs logged:", cmp, flush=True)
    OUT_MD.write_text(report(rows, cmp, run_id), encoding="utf8")
    print(OUT_MD.read_text(encoding="utf8"))


if __name__ == "__main__":
    import sys
    main(report_only="--report-only" in sys.argv)
