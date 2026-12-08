"""spoofing/followup/importance - part (a): which columns carry the `net` signal.  Permutation importance of the GBT trained on `net`
(task spoof) on the HELD-OUT TEST BLOCKS only (their normal + Spoofing rows); diagnostic, nothing is selected from it.
Run (from our_work/):   python -m spoofing.followup.importance      -> results/importance.json
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUR_WORK = HERE.parent.parent
if str(OUR_WORK) not in sys.path:
    sys.path.insert(0, str(OUR_WORK))

from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from spoofing.data import make_protocol  # noqa: E402
from spoofing.followup.features import PROTOCOL_K  # noqa: E402
from spoofing.followup.run_followup import PROTOCOLS, bank, prereg_sha  # noqa: E402

OUT = HERE / "results" / "importance.json"
REPEATS = 10
GROUPS = {"bytes_load": ["SrcBytes", "DstBytes", "TotBytes", "SrcLoad", "DstLoad", "Load", "Rate"],
          "packet_size": ["sMaxPktSz", "dMaxPktSz", "sMinPktSz", "dMinPktSz", "TotPkts"],
          "timing": ["SIntPkt", "DIntPkt", "SIntPktAct", "DIntPktAct", "SrcJitter", "DstJitter", "SrcGap", "DstGap", "Dur"],
          "loss": ["Loss", "pLoss", "pSrcLoss", "pDstLoss"],
          "other": ["Dport", "Trans"]}


def main():
    warnings.filterwarnings("ignore")
    sha = prereg_sha()
    b = bank()
    clean = b.clean
    out = {"prereg_sha256": sha, "repeats": REPEATS, "groups": GROUPS, "protocols": {}}
    for p in PROTOCOLS:
        F = b.config("net", PROTOCOL_K[p])
        cols = list(F.columns)
        assert sorted(sum(GROUPS.values(), [])) == sorted(cols), "groups must partition the 27 `net` columns"
        sp = make_protocol(p, clean.y)
        keep = (clean.cat == "normal") | (clean.cat == "Spoofing")
        y = (clean.cat == "Spoofing").astype(int)
        tr, te = sp["train"][keep[sp["train"]]], sp["test"][keep[sp["test"]]]
        gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced", early_stopping=False,
                                            random_state=0).fit(F.iloc[tr].to_numpy(), y[tr])
        Xte, yte = F.iloc[te].to_numpy(), y[te]
        base = roc_auc_score(yte, gb.predict_proba(Xte)[:, 1])
        rng = np.random.RandomState(0)

        def drop(idx):
            d = []
            for _ in range(REPEATS):
                perm = rng.permutation(len(te))
                Xp = Xte.copy()
                Xp[:, idx] = Xte[perm][:, idx]            # the same row permutation for every column of a group
                d.append(base - roc_auc_score(yte, gb.predict_proba(Xp)[:, 1]))
            return {"mean": float(np.mean(d)), "std": float(np.std(d))}

        out["protocols"][p] = {"test_rows": int(len(te)), "base_auc": float(base),
                               "single": {c: drop([i]) for i, c in enumerate(cols)},
                               "group": {g: drop([cols.index(c) for c in cs]) for g, cs in GROUPS.items()}}
        print(f"{p}: base AUC {base:.3f}", flush=True)
    OUT.write_text(json.dumps(out, indent=1), encoding="utf8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
