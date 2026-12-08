"""spoofing/operating_point/analysis - Part A (threshold by false-alarm rate, pre-registered) and Part B (burst onset, POST-HOC) from the stored scores.
Definitions: PREREGISTRATION.md.   Run (from our_work/):   python -m spoofing.operating_point.analysis      -> results/summary.md, results/analysis.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUR_WORK = HERE.parent.parent
if str(OUR_WORK) not in sys.path:
    sys.path.insert(0, str(OUR_WORK))

from spoofing.data import load_clean, make_protocol  # noqa: E402
from spoofing.followup.features import BLOCK_PROTOCOLS  # noqa: E402
from spoofing.operating_point.scores import CONFIGS, SCORES, key  # noqa: E402
from stages.s6_evaluation.metrics import best_threshold  # noqa: E402

RESULTS = HERE / "results"
LOGGED = HERE.parent / "followup" / "results" / "dp.jsonl"
SEEDS, RATES = (0, 1, 2), (0.01, 0.05, 0.10)
BUCKETS = (("1-3", 1, 3), ("4-10", 4, 10), ("11+", 11, 10 ** 9))
TYPES = ("Spoofing", "Data Alteration")
PRIMARY = "c20_blocks"


# ------------------------------------------------------------------------------------------------ Part A
def far_threshold(p_val: np.ndarray, normal_val: np.ndarray, rate: float) -> float:
    """k = floor(rate * n0); t = the (k+1)-th largest score among the normal validation rows; flag if p > t, so at most k normals are flagged."""
    s = np.sort(p_val[normal_val])[::-1]
    return float(s[int(np.floor(rate * len(s)))])


def part_a_cell(p_va, p_te, cat_va, cat_te, rate) -> dict:
    t = far_threshold(p_va, cat_va == "normal", rate)
    flag = p_te > t
    normal, sp, da = cat_te == "normal", cat_te == "Spoofing", cat_te == "Data Alteration"
    n_flag = int(flag.sum())
    return {"thr": t, "val_far": float((p_va > t)[cat_va == "normal"].mean()), "test_far": float(flag[normal].mean()),
            "rec_spoof": float(flag[sp].mean()), "rec_da": float(flag[da].mean()),
            "precision": float(flag[~normal].sum() / n_flag) if n_flag else 0.0, "n_flagged": n_flag}


# ------------------------------------------------------------------------------------------------ Part B
def bursts(cat: np.ndarray, test_pos: np.ndarray, kind: str) -> list[dict]:
    """Maximal runs of consecutive cleaned rows of `kind` inside the test blocks.  idx = indices into the test arrays.
    cut_start: the row before the run (outside the test block) is the same type, so the burst began before the block."""
    pos, runs, i = test_pos, [], 0
    while i < len(pos):
        if cat[pos[i]] != kind:
            i += 1
            continue
        j = i
        while j + 1 < len(pos) and pos[j + 1] == pos[j] + 1 and cat[pos[j + 1]] == kind:
            j += 1
        runs.append({"idx": np.arange(i, j + 1), "cut_start": bool(pos[i] > 0 and cat[pos[i] - 1] == kind)})
        i = j + 1
    return runs


def onset_stats(flag: np.ndarray, runs: list[dict]) -> dict:
    """flag over the test rows; position within a burst is 1-based from its first row inside the test block."""
    first, rows_by_bucket, hit_by_bucket = [], {b[0]: 0 for b in BUCKETS}, {b[0]: 0 for b in BUCKETS}
    for r in runs:
        f = flag[r["idx"]]
        first.append(int(np.argmax(f)) + 1 if f.any() else 0)
        for name, lo, hi in BUCKETS:
            seg = f[lo - 1: hi]
            rows_by_bucket[name] += len(seg)
            hit_by_bucket[name] += int(seg.sum())
    first = np.array(first)
    det = first > 0
    out = {"bursts": len(runs), "detected": float(det.mean()) if len(runs) else np.nan,
           "median_first": float(np.median(first[det])) if det.any() else np.nan,
           "never": float((~det).mean()) if len(runs) else np.nan}
    for name, lo, hi in BUCKETS:
        out[f"recall_{name}"] = hit_by_bucket[name] / rows_by_bucket[name] if rows_by_bucket[name] else np.nan
        out[f"first_in_{name}"] = float(((first >= lo) & (first <= hi)).mean()) if len(runs) else np.nan
    return out


def ms(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    return (float(v.mean()), float(v.std())) if len(v) else (np.nan, np.nan)


def fmt(t, d=3):
    return "n/a" if np.isnan(t[0]) else f"{t[0]:.{d}f}" + (f" ±{t[1]:.{d}f}" if t[1] >= 0.5 * 10 ** -d else "")


def table(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]


def main():
    sc = np.load(SCORES)
    clean = load_clean()
    cat = clean.cat
    logged = pd.DataFrame([json.loads(l) for l in LOGGED.read_text(encoding="utf8").splitlines()])
    A, B = [], []
    for proto in BLOCK_PROTOCOLS:
        sp = make_protocol(proto, clean.y)
        cat_va, cat_te, pos_te = cat[sp["val"]], cat[sp["test"]], sp["test"]
        runs = {k: bursts(cat, pos_te, k) for k in TYPES}
        for config in CONFIGS:
            for dp in (False, True):
                for seed in SEEDS:
                    p_va, p_te = sc[key(config, proto, seed, dp, "val")], sc[key(config, proto, seed, dp, "test")]
                    base = {"protocol": proto, "config": config, "dp": dp, "seed": seed}
                    for rate in RATES:
                        A.append({**base, "rate": rate, **part_a_cell(p_va, p_te, cat_va, cat_te, rate)})
                    thr_f1, _ = best_threshold((cat_va != "normal").astype(int), p_va)
                    flags = {"F1-tuned": p_te >= thr_f1, "5% false alarms": p_te > far_threshold(p_va, cat_va == "normal", 0.05)}
                    for tname, flag in flags.items():
                        for kind in TYPES:
                            for complete_only in (True, False):
                                rr = [r for r in runs[kind] if not (complete_only and r["cut_start"])]
                                B.append({**base, "threshold": tname, "type": kind, "complete_only": complete_only, **onset_stats(flag, rr)})
    dfa, dfb = pd.DataFrame(A), pd.DataFrame(B)
    dfa.to_json(RESULTS / "partA_cells.jsonl", orient="records", lines=True)
    dfb.to_json(RESULTS / "partB_cells.jsonl", orient="records", lines=True)

    lg = logged[logged.config.isin(CONFIGS) & logged.protocol.isin(BLOCK_PROTOCOLS)]
    lgm = lg.groupby(["config", "protocol", "dp"])[["rec_spoof_tuned", "rec_da_tuned", "prec_tuned"]].mean()
    name = lambda dp: "DP (eps 0.43)" if dp else "no DP"

    L = ["# Operating-point study - summary", "",
         "Generated by `python -m spoofing.operating_point.analysis` from the stored scores (`scores.npz`; the re-run reproduced the logged DP-step results, see "
         "`reproduction.json`). Federated 2025 DNN, 3 IID clients; block splits only. Cells: mean ±std over seeds 0-2. **Part A is pre-registered "
         "(PREREGISTRATION.md); Part B is POST-HOC.**", ""]
    # ---- Part A
    L += ["## Part A - threshold chosen by false-alarm rate on validation (pre-registered)", "",
          "Flag if p > t, where t is chosen on the *validation* normals so that at most the target share of them is flagged. Reported on the test blocks. "
          "`test FAR` = realised false-alarm rate on test normals (should be near the target; O1 = within a factor 2). "
          "The 1 % rows rest on only 13-17 validation rows and are **coarse**. Last two columns: the validation-F1-tuned threshold in the same cell (from `followup/results/dp.jsonl`).", ""]
    for proto in [PRIMARY] + [p for p in BLOCK_PROTOCOLS if p != PRIMARY]:
        L += [f"### {proto}" + (" (primary)" if proto == PRIMARY else ""), ""]
        rows = []
        for config in CONFIGS:
            for dp in (False, True):
                g = dfa[(dfa.protocol == proto) & (dfa.config == config) & (dfa.dp == dp)]
                lm = lgm.loc[(config, proto, dp)]
                for rate in RATES:
                    h = g[g.rate == rate]
                    far = h.test_far.mean()
                    o1 = "yes" if 0.5 * rate <= far <= 2 * rate else "no"
                    rows.append([config, name(dp), f"{rate:.0%}" + (" (coarse)" if rate == 0.01 else ""), fmt(ms(h.test_far)), o1, fmt(ms(h.rec_spoof)),
                                 fmt(ms(h.rec_da)), fmt(ms(h.precision)), f"{lm.rec_spoof_tuned:.3f}", f"{lm.prec_tuned:.3f}"])
        L += table(["config", "model", "target FAR", "test FAR", "O1", "Spoofing recall", "Data Alteration recall", "precision", "F1-tuned: Spoofing recall", "F1-tuned: precision"], rows) + [""]
    # verdicts
    L += ["### Pre-registered readings", ""]
    rows = []
    for config in CONFIGS:
        for dp in (False, True):
            per = {p: dfa[(dfa.protocol == p) & (dfa.config == config) & (dfa.dp == dp) & (dfa.rate == 0.05)] for p in BLOCK_PROTOCOLS}
            rec = [per[p].rec_spoof.mean() for p in BLOCK_PROTOCOLS]
            o1 = [0.025 <= per[p].test_far.mean() <= 0.10 for p in BLOCK_PROTOCOLS]
            o2 = all(r >= 0.30 for r in rec) and all(o1)
            o3 = []
            for p in BLOCK_PROTOCOLS:
                lm = lgm.loc[(config, p, dp)]
                for rate in (0.05, 0.10):
                    h = dfa[(dfa.protocol == p) & (dfa.config == config) & (dfa.dp == dp) & (dfa.rate == rate)]
                    o3.append(h.rec_spoof.mean() - lm.rec_spoof_tuned >= 0.10 and h.precision.mean() >= lm.prec_tuned - 0.15)
            rows.append([config, name(dp), " / ".join(f"{r:.2f}" for r in rec), "yes" if all(o1) else "no", "USEFUL" if o2 else "not useful", f"{sum(o3)}/{len(o3)}"])
    L += table(["config", "model", "Spoofing recall at 5 % (c10 / c20 / c40)", "O1 at 5 % in all three", "O2 (recall >= 0.30 everywhere and O1)", "O3: cells (3 protocols x {5 %, 10 %}) where the budget beats F1 tuning"], rows) + [""]

    # ---- Part B
    L += ["## Part B - burst onset (POST-HOC, not pre-registered)", "",
          "A burst is a maximal run of consecutive file rows of one attack type inside the test blocks; position is counted from its first row in the test block. "
          "Headline = bursts whose onset lies inside the block (`complete_only`); cut bursts are listed in the detail file. Recall by position = share of rows in that "
          "position bucket that are flagged. Mean over seeds, then simple mean over the three block protocols; per-protocol rows follow.", ""]
    for complete in (True,):
        sub = dfb[dfb.complete_only == complete]
        for tname in ("F1-tuned", "5% false alarms"):
            L += [f"### Threshold: {tname}", ""]
            rows = []
            for kind in TYPES:
                for config in CONFIGS:
                    for dp in (False, True):
                        g = sub[(sub.threshold == tname) & (sub.type == kind) & (sub.config == config) & (sub.dp == dp)]
                        per = g.groupby("protocol").mean(numeric_only=True)
                        rows.append([kind, config, name(dp), f"{per.bursts.sum():.0f}", f"{per.detected.mean():.2f}", f"{per.median_first.mean():.1f}"] +
                                    [f"{per[f'recall_{b[0]}'].mean():.2f}" for b in BUCKETS] + [f"{per.never.mean():.2f}"])
            L += table(["attack type", "config", "model", "bursts (3 protocols, per seed)", "bursts detected at all", "median first flagged row", "recall rows 1-3", "recall rows 4-10", "recall rows 11+", "never flagged"], rows) + [""]
    L += ["### Per protocol (complete bursts only)", ""]
    rows = []
    sub = dfb[dfb.complete_only]
    for tname in ("F1-tuned", "5% false alarms"):
        for kind in TYPES:
            for config in CONFIGS:
                for dp in (False, True):
                    for proto in BLOCK_PROTOCOLS:
                        g = sub[(sub.threshold == tname) & (sub.type == kind) & (sub.config == config) & (sub.dp == dp) & (sub.protocol == proto)]
                        rows.append([tname, kind, config, name(dp), proto, f"{g.bursts.mean():.0f}", fmt(ms(g.detected), 2), fmt(ms(g.median_first), 1)] + [fmt(ms(g[f"recall_{b[0]}"]), 2) for b in BUCKETS])
    L += table(["threshold", "type", "config", "model", "protocol", "bursts", "detected", "median first", "recall 1-3", "recall 4-10", "recall 11+"], rows) + [""]
    n_cut = {p: sum(r["cut_start"] for r in bursts(cat, make_protocol(p, clean.y)["test"], "Spoofing")) for p in BLOCK_PROTOCOLS}
    n_all = {p: len(bursts(cat, make_protocol(p, clean.y)["test"], "Spoofing")) for p in BLOCK_PROTOCOLS}
    L += ["Spoofing bursts in the test blocks / of which cut at the block start: " + ", ".join(f"{p}: {n_all[p]} / {n_cut[p]}" for p in BLOCK_PROTOCOLS) + ".", ""]
    far5 = dfa[dfa.rate == 0.05].groupby(["config", "dp"]).test_far.mean()
    L += ["### How to read Part B", "",
          "* **\"Detected at all\" is inflated by false alarms.** A burst is about 24 rows long; if each row were flagged independently with the realised test false-alarm rate f, "
          "at least one row of a 24-row burst would be flagged with probability 1-(1-f)^24. At the 5 % budget the realised rates are "
          + ", ".join(f"{c} {name(d)}: {far5[(c, d)]:.3f} (-> {1 - (1 - far5[(c, d)]) ** 24:.2f})" for c in CONFIGS for d in (False, True))
          + ". Flags are not independent, so this is only an order of magnitude, but it means a high \"detected at all\" for `net` is no evidence of detection; "
          "the recall-by-position columns, compared with the false-alarm rate, are the informative ones.",
          "* **Pre-registered O1/O2 outcome.** The budget transfers from validation to test blocks well for `c40_blocks` but not for `c10_blocks` / `c20_blocks`: the realised test "
          "false-alarm rate is above twice the 5 % target for `net+W10` there (see Part A), i.e. scores drift between validation and test blocks. O2 is therefore **not met**, "
          "and it would also fail on recall alone (`c40_blocks` Spoofing recall at 5 % is below 0.30).", ""]
    (RESULTS / "summary.md").write_text("\n".join(L), encoding="utf8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
