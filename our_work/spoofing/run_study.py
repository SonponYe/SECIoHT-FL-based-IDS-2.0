"""spoofing / run_study - the verification study defined in PREREGISTRATION.md.

For every (protocol, feature ablation, model, seed) it trains the model on three tasks (spoof, da, full), scores the test set
ONCE per model, and appends the rows to results/study.jsonl (resumable: finished jobs are skipped).
Refuses to run unless PREREGISTRATION.md is committed and unmodified.

Run (from our_work/):   python -m spoofing.run_study            (full study, 3 workers)
                        python -m spoofing.run_study --quick    (one seed, protocol a only: a smoke test, writes to results/quick.jsonl)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUR_WORK = HERE.parent
if str(OUR_WORK) not in sys.path:
    sys.path.insert(0, str(OUR_WORK))

from spoofing.data import CATS, PROTOCOLS, TASKS, feature_sets, guard, load_clean, make_protocol  # noqa: E402

PREREG = HERE / "PREREGISTRATION.md"
RESULTS = HERE / "results"
STUDY = RESULTS / "study.jsonl"
SEEDS = (0, 1, 2)
MODELS = ("gbt", "dnn")
ABLATIONS = ["all", "no_Sport", "no_Sport_Temp", "only_Sport_Temp", "network_only", "biometric_only", "network_no_Sport"]

_CACHE: dict = {}


def prereg_sha() -> str:
    """SHA-256 of the preregistration; raises unless that file is committed and identical to HEAD."""
    rel = PREREG.relative_to(OUR_WORK.parent).as_posix()
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=OUR_WORK.parent, capture_output=True).returncode == 0
    dirty = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=OUR_WORK.parent).returncode != 0
    if not tracked or dirty:
        raise SystemExit("PREREGISTRATION.md must be committed and unmodified before the study runs")
    return hashlib.sha256(PREREG.read_bytes()).hexdigest()


def _data():
    if "clean" not in _CACHE:
        _CACHE["clean"] = load_clean()
        _CACHE["fsets"] = feature_sets(list(_CACHE["clean"].X.columns))
    return _CACHE["clean"], _CACHE["fsets"]


# ------------------------------------------------------------------------------------------------ one fit
def _task_rows(cat: np.ndarray, y: np.ndarray, task: str):
    if task == "spoof":
        return (cat == "normal") | (cat == "Spoofing"), (cat == "Spoofing").astype(int)
    if task == "da":
        return (cat == "normal") | (cat == "Data Alteration"), (cat == "Data Alteration").astype(int)
    return np.ones(len(y), bool), y.astype(int)


def fit_predict(model: str, clean, cols: list[str], tr, va, te, y_task, seed: int):
    """Train on `tr` rows only; return P(attack) for the validation and the test rows.  `tr/va/te` are row positions."""
    import torch
    torch.set_num_threads(1)
    if model == "gbt":
        from sklearn.ensemble import HistGradientBoostingClassifier
        gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced", early_stopping=False,
                                            random_state=seed).fit(clean.X.iloc[tr][cols].to_numpy(), y_task[tr])
        return gb.predict_proba(clean.X.iloc[va][cols].to_numpy())[:, 1], gb.predict_proba(clean.X.iloc[te][cols].to_numpy())[:, 1]
    from sklearn.preprocessing import StandardScaler
    from baseline_2023.fl2023 import train_central
    from baseline_2023.training import predict_proba_2023
    scaler = StandardScaler().fit(clean.X.iloc[tr][cols])                   # unbalanced training rows, file order
    order = np.random.RandomState(seed).permutation(tr)                      # the honest pipeline's iid partition of one client
    X, y = scaler.transform(clean.X.iloc[order][cols]), y_task[order]
    rng = np.random.RandomState(seed)                                        # the honest pipeline's balancing (ratio 1, seed + client 0)
    pos_i, neg_i = np.where(y == 1)[0], np.where(y == 0)[0]
    keep_neg = neg_i if len(neg_i) < len(pos_i) else rng.choice(neg_i, size=len(pos_i), replace=False)
    keep = rng.permutation(np.concatenate([pos_i, keep_neg]))
    Xva = scaler.transform(clean.X.iloc[va][cols])
    fit = train_central(X[keep], y[keep], Xva, y_task[va], seed)
    return predict_proba_2023(fit["model"], Xva), predict_proba_2023(fit["model"], scaler.transform(clean.X.iloc[te][cols]))


def score_rows(base: dict, task: str, y_va, p_va, y_te, p_te, cat_te, ok: dict) -> dict:
    from sklearn.metrics import roc_auc_score
    from stages.s6_evaluation.metrics import best_threshold, metrics
    row = dict(base, task=task, n_test=int(len(y_te)), n_test_attacks=int(y_te.sum()))
    if len(set(y_va)) < 2 or len(set(y_te)) < 2:
        return dict(row, status="not estimable (one class missing)")
    thr, val_f1 = best_threshold(y_va, p_va)
    row.update(status="ok", auc=float(roc_auc_score(y_te, p_te)), thr=float(thr), val_f1=float(val_f1))
    for tag, t in (("t05", 0.5), ("tuned", thr)):
        m = metrics(y_te, p_te, t)
        row.update({f"{k}_{tag}": float(m[k]) for k in ("acc", "prec", "rec", "f1")}, **{f"{k}_{tag}": int(m[k]) for k in ("tp", "tn", "fp", "fn")})
        if task == "full":
            pred = p_te >= t
            for nm, c in (("spoof", "Spoofing"), ("da", "Data Alteration")):
                row[f"rec_{nm}_{tag}"] = float(pred[cat_te == c].mean()) if ok["per_type"] and (cat_te == c).any() else None
    if task == "full":
        for nm, c in (("spoof", "Spoofing"), ("da", "Data Alteration")):
            sub = (cat_te == "normal") | (cat_te == c)
            row[f"auc_{nm}_in_full"] = float(roc_auc_score((cat_te[sub] == c).astype(int), p_te[sub])) if ok["per_type"] else None
    return row


def run_job(job: tuple, sha: str) -> list[dict]:
    protocol, ablation, model, seed = job
    warnings.filterwarnings("ignore")
    clean, fsets = _data()
    split = make_protocol(protocol, clean.y)
    ok = guard(clean.cat, split)
    cols = fsets[ablation]
    rows, t0 = [], time.perf_counter()
    for task in TASKS:
        base = {"protocol": protocol, "ablation": ablation, "model": model, "seed": seed, "n_features": len(cols), "prereg_sha256": sha}
        estimable = ok["binary"] if task == "full" else ok[task]
        if not estimable:
            rows.append(dict(base, task=task, status="not estimable (degenerate protocol: fewer than 20 rows of a type)"))
            continue
        mask, y_task = _task_rows(clean.cat, clean.y, task)
        tr, va, te = (split[s][mask[split[s]]] for s in ("train", "val", "test"))
        p_va, p_te = fit_predict(model, clean, cols, tr, va, te, y_task, seed)
        rows.append(score_rows(base, task, y_task[va], p_va, y_task[te], p_te, clean.cat[te], ok))
    for r in rows:
        r["job_seconds"] = round(time.perf_counter() - t0, 1)
    return rows


def done_keys(path: Path) -> set:
    if not path.exists():
        return set()
    return {(r["protocol"], r["ablation"], r["model"], r["seed"]) for r in map(json.loads, path.read_text(encoding="utf8").splitlines())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    sha = prereg_sha()
    out = RESULTS / ("quick.jsonl" if a.quick else "study.jsonl")
    RESULTS.mkdir(exist_ok=True)
    protocols, seeds = (["a_random"], (0,)) if a.quick else (PROTOCOLS, SEEDS)
    jobs = [(p, ab, m, s) for m in ("dnn", "gbt") for p in protocols for ab in ABLATIONS for s in seeds]
    finished = done_keys(out)
    todo = [j for j in jobs if j not in finished]
    print(f"{datetime.now():%H:%M:%S} prereg sha256 {sha[:16]} | {len(jobs)} jobs, {len(finished)} already done, {len(todo)} to run", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex, open(out, "a", encoding="utf8") as f:
        futs = {ex.submit(run_job, j, sha): j for j in todo}
        for i, fu in enumerate(as_completed(futs), 1):
            for r in fu.result():
                f.write(json.dumps(r) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} jobs done, {(time.time() - t0) / 60:.1f} min", flush=True)
    print("finished", out)


if __name__ == "__main__":
    main()
