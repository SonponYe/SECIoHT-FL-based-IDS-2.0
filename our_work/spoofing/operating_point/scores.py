"""spoofing/operating_point/scores - re-run the follow-up DP-step jobs for `net` and `net+W10` and STORE the validation / test probabilities.

Same code path as spoofing/followup/dp_run.py (federated 2025 DNN, 3 IID clients, 10 rounds x 3 local epochs, eps-matched DP at 0.44 or no DP).
It then compares the confusion counts and the tuned threshold with the logged dp.jsonl; any mismatch stops the study.
Refuses to run unless operating_point/PREREGISTRATION.md is committed and unmodified.

Run (from our_work/):   python -m spoofing.operating_point.scores [--workers 3]      -> results/scores.npz, results/reproduction.json
"""
from __future__ import annotations

import argparse
import functools
import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUR_WORK = HERE.parent.parent
if str(OUR_WORK) not in sys.path:
    sys.path.insert(0, str(OUR_WORK))

from spoofing.data import make_protocol  # noqa: E402
from spoofing.followup.features import BLOCK_PROTOCOLS, PROTOCOL_K  # noqa: E402
from spoofing.followup.run_followup import SEEDS, bank, prereg_sha  # noqa: E402

PREREG = HERE / "PREREGISTRATION.md"
RESULTS = HERE / "results"
SCORES, REPRO = RESULTS / "scores.npz", RESULTS / "reproduction.json"
LOGGED = HERE.parent / "followup" / "results" / "dp.jsonl"
CONFIGS = ("net", "net+W10")
ROUNDS, LOCAL = 10, 3


def key(config, protocol, seed, dp, part) -> str:
    return f"{config}|{protocol}|{seed}|{'dp' if dp else 'nodp'}|{part}"


def run_job(job: tuple) -> dict:
    import torch
    from sklearn.preprocessing import StandardScaler
    from stages.s1_preprocessing.partitioning import iid_parts
    from stages.s1_preprocessing.protocols import client_balance
    from stages.s2_models.dnn import DNN
    from stages.s3_training.recipes import load_recipe
    from stages.s4_federated.simulation import eval_state, run_fl
    from stages.s5_privacy.dp_settings import dp_grid
    from stages.s6_evaluation.metrics import best_threshold, metrics
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    config, protocol, seed, with_dp = job
    b = bank()
    clean = b.clean
    F = b.config(config, PROTOCOL_K[protocol])
    sp = make_protocol(protocol, clean.y)
    scaler = StandardScaler().fit(F.iloc[sp["train"]])
    prep = lambda idx: np.nan_to_num(scaler.transform(F.iloc[idx]), nan=0.0)
    Xtr, Xva, Xte = prep(sp["train"]), prep(sp["val"]), prep(sp["test"])
    ytr, yva, yte = clean.y[sp["train"]], clean.y[sp["val"]], clean.y[sp["test"]]
    recipe = load_recipe("honest")
    cfg = [c for c in dp_grid("full", recipe) if c["setting"] == f"DP eps-matched 0.44 clip=1 opt={recipe['opt']}"][0]
    dp = dict(noise=cfg["noise"], clip=cfg["clip"], delta=cfg["delta"], target_eps=cfg["target_eps"]) if with_dp else None
    make_model = functools.partial(DNN, input_dim=F.shape[1])
    res = run_fl(make_model, iid_parts(Xtr, ytr, seed, 3), ROUNDS, LOCAL, recipe, dp=dp, seed=seed,
                 client_bal=client_balance("honest", recipe["balance"]), trace_eps=False)
    g = res["cstates"][0]
    p_va, p_te = eval_state(make_model, g, Xva), eval_state(make_model, g, Xte)
    thr, _ = best_threshold(yva, p_va)
    m = metrics(yte, p_te, thr)
    return {"job": job, "p_va": p_va, "p_te": p_te, "eps": None if res["eps"] is None else float(res["eps"]),
            "tuned": {"thr": float(thr), **{k: int(m[k]) for k in ("tp", "tn", "fp", "fn")}}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    sha = prereg_sha(PREREG)
    RESULTS.mkdir(exist_ok=True)
    jobs = [(c, p, s, d) for d in (True, False) for c in CONFIGS for p in BLOCK_PROTOCOLS for s in SEEDS]
    print(f"prereg {sha[:16]} | {len(jobs)} jobs", flush=True)
    t0, out, repro = time.time(), {}, []
    logged = {(r["config"], r["protocol"], r["seed"], r["dp"]): r for r in map(json.loads, LOGGED.read_text(encoding="utf8").splitlines())}
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(run_job, j): j for j in jobs}
        for i, fu in enumerate(as_completed(futs), 1):
            r = fu.result()
            c, p, s, d = r["job"]
            out[key(c, p, s, d, "val")], out[key(c, p, s, d, "test")] = r["p_va"].astype(np.float64), r["p_te"].astype(np.float64)
            o = logged[(c, p, s, d)]
            same = all(r["tuned"][k] == o[f"{k}_tuned"] for k in ("tp", "tn", "fp", "fn")) and abs(r["tuned"]["thr"] - o["thr"]) < 1e-9
            repro.append({"config": c, "protocol": p, "seed": s, "dp": d, "same_as_logged": bool(same), "eps": r["eps"],
                          "now": r["tuned"], "logged": {k: o[f"{k}_tuned"] for k in ("tp", "tn", "fp", "fn")} | {"thr": o["thr"]}})
            if i % 6 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} jobs, {(time.time() - t0) / 60:.1f} min", flush=True)
    np.savez_compressed(SCORES, **out)
    n_same = sum(r["same_as_logged"] for r in repro)
    REPRO.write_text(json.dumps({"prereg_sha256": sha, "jobs": len(repro), "identical_to_logged_dp_jsonl": n_same, "rows": repro}, indent=1), encoding="utf8")
    print(f"reproduction: {n_same}/{len(repro)} jobs identical to the logged dp.jsonl (confusion counts and tuned threshold)")
    if n_same != len(repro):
        raise SystemExit("the stored-score re-run does NOT reproduce the logged DP-step results; do not use these scores")


if __name__ == "__main__":
    main()
