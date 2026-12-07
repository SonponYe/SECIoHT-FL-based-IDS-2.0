"""spoofing/followup/features - the feature configurations of the follow-up study (see followup/PREREGISTRATION.md).

* window features: mean / std of nine columns over the previous k flows of the SAME block (no look-ahead, never across a block
  boundary; the first row of a block has no past row -> NaN);
* identifier flags ID1 / ID2 from SrcAddr / SrcMac (clearly labelled identifier-based everywhere).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUR_WORK = Path(__file__).resolve().parent.parent.parent
if str(OUR_WORK) not in sys.path:
    sys.path.insert(0, str(OUR_WORK))

from spoofing.data import Clean, feature_sets  # noqa: E402

WINDOW_COLS = ["DstJitter", "SrcJitter", "SIntPkt", "DIntPkt", "Dur", "SrcBytes", "DstBytes", "Load", "Rate"]
KS = (5, 10, 25)
PROTOCOL_K = {"c10_blocks": 10, "c20_blocks": 20, "c40_blocks": 40, "a_random": 20}     # a_random reuses the 20-block windows
PRIMARY, BLOCK_PROTOCOLS, COMPARISON = "c20_blocks", ["c10_blocks", "c20_blocks", "c40_blocks"], "a_random"
IDENTIFIER_CONFIGS = ["ID1", "ID1+net+W5", "ID1+net+W10", "ID1+net+W25", "ID2", "ID2+net+W10"]
CONFIGS = (["net", "x34"] + [f"W{k}" for k in KS] + [f"net+W{k}" for k in KS] + [f"x34+W{k}" for k in KS] + IDENTIFIER_CONFIGS)
NON_IDENTIFIER = [c for c in CONFIGS if c not in IDENTIFIER_CONFIGS]


def block_of_row(n: int, K: int) -> np.ndarray:
    """Block index of every cleaned row for K contiguous near-equal blocks (the same cut as spoofing.data.make_protocol)."""
    out = np.empty(n, dtype=int)
    for b, idx in enumerate(np.array_split(np.arange(n), K)):
        out[idx] = b
    return out


def window_features(clean: Clean, K: int, k: int) -> pd.DataFrame:
    """18 columns: <col>__mean<k> and <col>__std<k> over the previous k flows of the same block (row i uses rows i-k..i-1)."""
    block = block_of_row(clean.n, K)
    out = {}
    for c in WINDOW_COLS:
        v = pd.Series(clean.X[c].to_numpy(dtype=float))
        mean, std = np.full(clean.n, np.nan), np.full(clean.n, np.nan)
        for b in range(K):
            idx = np.where(block == b)[0]
            past = v.iloc[idx].shift(1)                                    # row i sees rows < i of its block only
            roll = past.rolling(k, min_periods=1)
            mean[idx], std[idx] = roll.mean().to_numpy(), roll.std(ddof=0).to_numpy()
        out[f"{c}__mean{k}"], out[f"{c}__std{k}"] = mean, std
    return pd.DataFrame(out, index=clean.X.index)


def identifier_flags(clean: Clean) -> pd.DataFrame:
    """ID1: this SrcAddr was seen EARLIER in the file with a different SrcMac.  ID2: this SrcMac differs from the SrcMac the SrcAddr was
    FIRST seen with.  Computed over the cleaned rows in file order from the raw identifier columns."""
    addr, mac = clean.raw["SrcAddr"].to_numpy()[clean.fp], clean.raw["SrcMac"].to_numpy()[clean.fp]
    seen: dict = {}
    id1, id2 = np.zeros(clean.n, int), np.zeros(clean.n, int)
    for i in range(clean.n):
        first, macs = seen.setdefault(addr[i], (mac[i], set()))
        id1[i] = int(any(m != mac[i] for m in macs))
        id2[i] = int(mac[i] != first)
        macs.add(mac[i])
    return pd.DataFrame({"ID1": id1, "ID2": id2}, index=clean.X.index)


class FeatureBank:
    """Builds and caches the feature table of every configuration for every block count K."""

    def __init__(self, clean: Clean):
        self.clean = clean
        self.fs = feature_sets(list(clean.X.columns))
        self._win: dict = {}
        self._id = None

    def window(self, K: int, k: int) -> pd.DataFrame:
        if (K, k) not in self._win:
            self._win[(K, k)] = window_features(self.clean, K, k)
        return self._win[(K, k)]

    def ids(self) -> pd.DataFrame:
        if self._id is None:
            self._id = identifier_flags(self.clean)
        return self._id

    def config(self, cid: str, K: int) -> pd.DataFrame:
        X = self.clean.X
        base = {"net": X[self.fs["network_no_Sport"]], "x34": X[self.fs["no_Sport_Temp"]]}
        parts = []
        for tok in cid.split("+"):
            if tok in base:
                parts.append(base[tok])
            elif tok.startswith("W"):
                w = self.window(K, int(tok[1:]))
                parts.append(w)
            elif tok in ("ID1", "ID2"):
                parts.append(self.ids()[[tok]])
            else:
                raise ValueError(cid)
        frame = pd.concat(parts, axis=1)
        assert frame.index.equals(X.index) and not frame.columns.duplicated().any()
        assert "Sport" not in frame.columns and "Temp" not in frame.columns
        return frame
