"""spoofing/followup/run_followup - the follow-up study defined in followup/PREREGISTRATION.md.

For every (protocol, configuration, model, seed): train on tasks spoof and full, score the test blocks once, append rows to
results/study.jsonl (resumable).  Refuses to run unless the follow-up PREREGISTRATION.md is committed and unmodified.

Run (from our_work/):   python -m spoofing.followup.run_followup [--workers 3]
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
OUR_WORK = HERE.parent.parent
if str(OUR_WORK) not in sys.path:
    sys.path.insert(0, str(OUR_WORK))

from spoofing.data import guard, load_clean, make_protocol  # noqa: E402
from spoofing.followup.features import (BLOCK_PROTOCOLS, COMPARISON, CONFIGS, PROTOCOL_K, FeatureBank)  # noqa: E402
from spoofing.run_study import _task_rows, score_rows  # noqa: E402

PREREG = HERE / "PREREGISTRATION.md"
RESULTS = HERE / "results"
STUDY = RESULTS / "study.jsonl"
SEEDS = (0, 1, 2)
MODELS = ("gbt", "dnn")
TASKS = ("spoof", "full")
PROTOCOLS = BLOCK_PROTOCOLS + [COMPARISON]
_CACHE: dict = {}


def prereg_sha(path: Path = PREREG) -> str:
    rel = path.relative_to(OUR_WORK.parent).as_posix()
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=OUR_WORK.parent, capture_output=True).returncode == 0
    dirty = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=OUR_WORK.parent).returncode != 0
    if not tracked or dirty:
        raise SystemExit(f"{rel} must be committed and unmodified before the study runs")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bank() -> FeatureBank:
    if "bank" not in _CACHE:
        _CACHE["bank"] = FeatureBank(load_clean())
    return _CACHE["bank"]


def fit_predict(model: str, F, seed: int, y_task: np.ndarray, tr, va, te):
    """F = feature DataFrame of the configuration (NaN allowed).  Train on `tr` only; return P(attack) for `va` and `te`."""
    import torch
    torch.set_num_threads(1)
    if model == "gbt":
        from sklearn.ensemble import HistGradientBoostingClassifier
        gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced", early_stopping=False,
                                            random_state=seed).fit(F.iloc[tr].to_numpy(), y_task[tr])
        return gb.predict_proba(F.iloc[va].to_numpy())[:, 1], gb.predict_proba(F.iloc[te].to_numpy())[:, 1]
    from sklearn.preprocessing import StandardScaler
    from baseline_2023.fl2023 import train_central
    from baseline_2023.training import predict_proba_2023
    scaler = StandardScaler().fit(F.iloc[tr])                                  # NaN-aware; unbalanced training rows
    prep = lambda idx: np.nan_to_num(scaler.transform(F.iloc[idx]), nan=0.0)   # NaN (first row of a block) -> training mean (0)
    order = np.random.RandomState(seed).permutation(tr)
    X, y = prep(order), y_task[order]
    rng = np.random.RandomState(seed)
    pos_i, neg_i = np.where(y == 1)[0], np.where(y == 0)[0]
    keep_neg = neg_i if len(neg_i) < len(pos_i) else rng.choice(neg_i, size=len(pos_i), replace=False)
    keep = rng.permutation(np.concatenate([pos_i, keep_neg]))
    Xva = prep(va)
    fit = train_central(X[keep], y[keep], Xva, y_task[va], seed)
    return predict_proba_2023(fit["model"], Xva), predict_proba_2023(fit["model"], prep(te))


def run_job(job: tuple, sha: str) -> list[dict]:
    protocol, config, model, seed = job
    warnings.filterwarnings("ignore")
    b = bank()
    clean = b.clean
    F = b.config(config, PROTOCOL_K[protocol])
    split = make_protocol(protocol, clean.y)
    ok = guard(clean.cat, split)
    rows, t0 = [], time.perf_counter()
    for task in TASKS:
        base = {"protocol": protocol, "config": config, "model": model, "seed": seed, "n_features": int(F.shape[1]), "prereg_sha256": sha}
        if not (ok["binary"] if task == "full" else ok["spoof"]):
            rows.append(dict(base, task=task, status="not estimable (degenerate protocol)"))
            continue
        mask, y_task = _task_rows(clean.cat, clean.y, task)
        tr, va, te = (split[s][mask[split[s]]] for s in ("train", "val", "test"))
        p_va, p_te = fit_predict(model, F, seed, y_task, tr, va, te)
        rows.append(score_rows(base, task, y_task[va], p_va, y_task[te], p_te, clean.cat[te], ok))
    for r in rows:
        r["job_seconds"] = round(time.perf_counter() - t0, 1)
    return rows


def done_keys(path: Path) -> set:
    if not path.exists():
        return set()
    return {(r["protocol"], r["config"], r["model"], r["seed"]) for r in map(json.loads, path.read_text(encoding="utf8").splitlines())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--only-model", choices=MODELS)
    a = ap.parse_args()
    sha = prereg_sha()
    RESULTS.mkdir(exist_ok=True)
    jobs = [(p, c, m, s) for m in ("dnn", "gbt") if a.only_model in (None, m) for p in PROTOCOLS for c in CONFIGS for s in SEEDS]
    finished = done_keys(STUDY)
    todo = [j for j in jobs if j not in finished]
    print(f"{datetime.now():%H:%M:%S} prereg sha256 {sha[:16]} | {len(jobs)} jobs, {len(finished)} done, {len(todo)} to run", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex, open(STUDY, "a", encoding="utf8") as f:
        futs = {ex.submit(run_job, j, sha): j for j in todo}
        for i, fu in enumerate(as_completed(futs), 1):
            for r in fu.result():
                f.write(json.dumps(r) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} jobs, {(time.time() - t0) / 60:.1f} min", flush=True)
    print("finished", STUDY)


if __name__ == "__main__":
    main()
