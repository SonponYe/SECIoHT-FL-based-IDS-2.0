"""spoofing / data - the cleaned data in public-file order, the test protocols and the feature ablations.

Everything here is defined in PREREGISTRATION.md.  The data come from the existing honest pipeline (steps 1-2), which is only
imported, never changed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from baseline_2023.pipeline import run_until

BIOMETRIC = ["Temp", "SpO2", "Pulse_Rate", "SYS", "DIA", "Heart_rate", "Resp_Rate", "ST"]
CATS = ("normal", "Spoofing", "Data Alteration")
PROTOCOLS = ["a_random", "b_time", "c10_blocks", "c20_blocks", "c40_blocks"]
TASKS = ("spoof", "da", "full")
MIN_ROWS = 20                       # degenerate-protocol guard (preregistered)


@dataclass
class Clean:
    X: pd.DataFrame                 # 36 features, one row per cleaned file row, in file order
    y: np.ndarray                   # 0/1 attack label
    cat: np.ndarray                 # 'normal' | 'Spoofing' | 'Data Alteration'
    fp: np.ndarray                  # public-file row number of every row (file position)
    raw: pd.DataFrame               # the raw CSV (only for the identifier crosstab; never used as input)

    @property
    def n(self) -> int:
        return len(self.y)


def load_clean() -> Clean:
    S = run_until("honest", 1, 0, upto=2)          # steps 1-2 of the honest pipeline: load, clean
    df = S["df"]
    assert list(df.index) == sorted(df.index), "cleaned rows are not in file order"
    return Clean(X=df.drop(columns=["Label"]), y=df["Label"].to_numpy(), cat=np.asarray(S["cat"], dtype=object),
                 fp=df.index.to_numpy(), raw=S["raw"])


def feature_sets(columns: list[str]) -> dict[str, list[str]]:
    network = [c for c in columns if c not in BIOMETRIC]
    assert len(network) == 28 and len(BIOMETRIC) == 8 and set(BIOMETRIC) <= set(columns)
    return {"all": list(columns),
            "no_Sport": [c for c in columns if c != "Sport"],
            "no_Sport_Temp": [c for c in columns if c not in ("Sport", "Temp")],
            "only_Sport_Temp": ["Sport", "Temp"],
            "network_only": network,
            "biometric_only": list(BIOMETRIC),
            "network_no_Sport": [c for c in network if c != "Sport"]}


# ------------------------------------------------------------------------------------------------ protocols
def make_protocol(name: str, y: np.ndarray) -> dict[str, np.ndarray]:
    """Row POSITIONS (indices into the cleaned arrays, ascending = file order) of train / val / test."""
    n = len(y)
    pos = np.arange(n)
    if name == "a_random":                                   # identical to the honest pipeline's step 3
        trval, test = train_test_split(pos, test_size=0.2, stratify=y, random_state=42)
        train, val = train_test_split(trval, test_size=0.15, stratify=y[trval], random_state=42)
    elif name == "b_time":
        n_test = math.ceil(0.2 * n)
        m = n - n_test
        n_val = math.ceil(0.15 * m)
        test, val, train = pos[m:], pos[m - n_val:m], pos[:m - n_val]
    elif name.startswith("c") and name.endswith("_blocks"):
        k = int(name[1:-len("_blocks")])
        blocks = np.array_split(pos, k)
        is_test = [(i + 1) % 5 == 0 for i in range(k)]
        rest = [i for i in range(k) if not is_test[i]]
        is_val = {b for r, b in enumerate(rest) if r % 7 == 3}
        test = np.concatenate([blocks[i] for i in range(k) if is_test[i]])
        val = np.concatenate([blocks[i] for i in rest if i in is_val])
        train = np.concatenate([blocks[i] for i in rest if i not in is_val])
    else:
        raise ValueError(name)
    out = {"train": np.sort(train), "val": np.sort(val), "test": np.sort(test)}
    assert len(set(out["train"]) | set(out["val"]) | set(out["test"])) == n and \
        sum(len(v) for v in out.values()) == n, "train/val/test must partition the cleaned rows"
    return out


def counts(cat: np.ndarray, idx: np.ndarray) -> dict[str, int]:
    return {c: int((cat[idx] == c).sum()) for c in CATS}


def guard(cat: np.ndarray, split: dict[str, np.ndarray]) -> dict[str, bool]:
    """Which parts of the evaluation are estimable under this protocol (preregistered: >= 20 rows of a type in train, val and test)."""
    ok = {t: all(counts(cat, split[s])[t] >= MIN_ROWS for s in ("train", "val", "test")) for t in ("Spoofing", "Data Alteration")}
    attacks = all(sum(counts(cat, split[s])[t] for t in ("Spoofing", "Data Alteration")) >= MIN_ROWS for s in ("train", "val", "test"))
    return {"spoof": ok["Spoofing"], "da": ok["Data Alteration"], "binary": attacks, "per_type": ok["Spoofing"] and ok["Data Alteration"]}
