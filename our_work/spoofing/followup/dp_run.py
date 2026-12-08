"""spoofing/followup/dp_run - step 3: configurations that reach AUC >= 0.70 under all three block splits (rule F3, non-identifier only), trained
federated with and without differential privacy (epsilon 0.44, delta 1e-4), same setup as paper_2025/per_attack_dp.py.

Run (from our_work/):   python -m spoofing.followup.dp_run [--select-only] [--workers 3]      -> results/dp_candidates.json, results/dp.jsonl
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
import pandas as pd

HERE = Path(__file__).resolve().parent
OUR_WORK = HERE.parent.parent
if str(OUR_WORK) not in sys.path:
    sys.path.insert(0, str(OUR_WORK))

from spoofing.data import guard, make_protocol  # noqa: E402
from spoofing.followup.features import BLOCK_PROTOCOLS, NON_IDENTIFIER, PROTOCOL_K  # noqa: E402
from spoofing.followup.run_followup import PROTOCOLS, SEEDS, STUDY, bank, prereg_sha  # noqa: E402
from spoofing.run_study import score_rows  # noqa: E402

RESULTS = HERE / "results"
CANDIDATES, DP_OUT = RESULTS / "dp_candidates.json", RESULTS / "dp.jsonl"
THRESHOLD, MAX_CANDIDATES, ROUNDS, LOCAL = 0.70, 4, 10, 3


def select_candidates() -> dict:
    """Rule F3 (pre-registered): non-identifier configurations whose mean step 7 DNN spoof-task AUC is >= 0.70 under each block protocol;
    the (up to) 4 with the highest mean over the three protocols."""
    df = pd.DataFrame([json.loads(l) for l in STUDY.read_text(encoding="utf8").splitlines()])
    df = df[(df.status == "ok") & (df.task == "spoof") & (df.model == "dnn") & df.protocol.isin(BLOCK_PROTOCOLS) & df.config.isin(NON_IDENTIFIER)]
    auc = df.groupby(["config", "protocol"]).auc.mean().unstack()
    auc["mean_over_blocks"] = auc[BLOCK_PROTOCOLS].mean(axis=1)
    qual = auc[(auc[BLOCK_PROTOCOLS] >= THRESHOLD).all(axis=1)].sort_values("mean_over_blocks", ascending=False)
    cands = list(qual.index[:MAX_CANDIDATES])
    if "net" in qual.index and "net" not in cands:        # PREREGISTRATION.md F3 says both "top 4" and "if `net` qualifies it is among them": we run both
        cands.append("net")
    return {"rule": f"non-identifier, DNN spoof AUC >= {THRESHOLD} under c10, c20 and c40; the top {MAX_CANDIDATES} by mean, plus `net` if it qualifies "
                    "(the pre-registered text says both; running both resolves the inconsistency)",
            "table": auc.round(4).reset_index().to_dict("records"), "qualifying": list(qual.index), "candidates": cands}


def run_job(job: tuple, sha: str) -> dict:
    import torch
    from sklearn.preprocessing import StandardScaler
    from stages.s1_preprocessing.partitioning import iid_parts
    from stages.s1_preprocessing.protocols import client_balance
    from stages.s2_models.dnn import DNN
    from stages.s3_training.recipes import load_recipe
    from stages.s4_federated.simulation import eval_state, run_fl
    from stages.s5_privacy.dp_settings import dp_grid
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    config, protocol, seed, with_dp = job
    t0 = time.perf_counter()
    b = bank()
    clean = b.clean
    F = b.config(config, PROTOCOL_K[protocol])
    sp = make_protocol(protocol, clean.y)
    ok = guard(clean.cat, sp)
    scaler = StandardScaler().fit(F.iloc[sp["train"]])
    prep = lambda idx: np.nan_to_num(scaler.transform(F.iloc[idx]), nan=0.0)
    Xtr, Xva, Xte = prep(sp["train"]), prep(sp["val"]), prep(sp["test"])
    ytr, yva, yte = clean.y[sp["train"]], clean.y[sp["val"]], clean.y[sp["test"]]
    recipe = load_recipe("honest")
    cfg = [c for c in dp_grid("full", recipe) if c["setting"] == f"DP eps-matched 0.44 clip=1 opt={recipe['opt']}"][0]
    dp = dict(noise=cfg["noise"], clip=cfg["clip"], delta=cfg["delta"], target_eps=cfg["target_eps"]) if with_dp else None
    make_model = functools.partial(DNN, input_dim=F.shape[1])
    parts = iid_parts(Xtr, ytr, seed, 3)
    res = run_fl(make_model, parts, ROUNDS, LOCAL, recipe, dp=dp, seed=seed, client_bal=client_balance("honest", recipe["balance"]), trace_eps=False)
    g = res["cstates"][0]
    base = {"config": config, "protocol": protocol, "seed": seed, "dp": bool(with_dp), "model": "DNN 2025 (federated, 3 IID clients)", "n_features": int(F.shape[1]),
            "setting": cfg["setting"] if with_dp else "no DP (same federation)", "eps": None if res["eps"] is None else round(float(res["eps"]), 4),
            "noise": None if res["noise"] is None else round(float(res["noise"]), 4), "delta": cfg["delta"] if with_dp else None, "prereg_sha256": sha}
    row = score_rows(base, "full", yva, eval_state(make_model, g, Xva), yte, eval_state(make_model, g, Xte), clean.cat[sp["test"]], ok)
    row["job_seconds"] = round(time.perf_counter() - t0, 1)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--select-only", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    sha = prereg_sha()
    RESULTS.mkdir(exist_ok=True)
    sel = select_candidates()
    CANDIDATES.write_text(json.dumps(sel, indent=1), encoding="utf8")
    print("qualifying:", sel["qualifying"], "| candidates:", sel["candidates"], flush=True)
    if a.select_only or not sel["candidates"]:
        print("no DP runs" if not sel["candidates"] else "selection only")
        return
    done = set()
    if DP_OUT.exists():
        done = {(r["config"], r["protocol"], r["seed"], r["dp"]) for r in map(json.loads, DP_OUT.read_text(encoding="utf8").splitlines())}
    jobs = [(c, p, s, d) for d in (True, False) for c in sel["candidates"] for p in PROTOCOLS for s in SEEDS if (c, p, s, d) not in done]
    print(f"{len(jobs)} DP jobs to run", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex, open(DP_OUT, "a", encoding="utf8") as f:
        futs = {ex.submit(run_job, j, sha): j for j in jobs}
        for i, fu in enumerate(as_completed(futs), 1):
            f.write(json.dumps(fu.result()) + "\n")
            f.flush()
            if i % 6 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} jobs, {(time.time() - t0) / 60:.1f} min", flush=True)
    print("finished", DP_OUT)


if __name__ == "__main__":
    main()
