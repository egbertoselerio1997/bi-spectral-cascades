"""Leakage-aware loaders for the two treatment-train case studies.

Both loaders return a daily calendar-indexed DataFrame. Missing days are NaN rows. Column names
follow the pattern <constituent>_<stage>, and stage 0 is always the plant influent.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"

# The final evaluation periods were fixed before any model development (see RESEARCH_TOPIC.md).
TEST_START = {"ismailia": pd.Timestamp("2006-01-01"), "uci": pd.Timestamp("1991-05-01")}
# Development validation blocks used by the E3 and E5 experiments.
VALID_START = {"ismailia": pd.Timestamp("2004-01-01"), "uci": pd.Timestamp("1990-11-01")}


def _interpolation_mask(raw: pd.Series) -> np.ndarray:
    """Flag values that were produced by linear interpolation in the published file.

    The flag uses two signatures. Values with at least four decimals carry floating-point residue
    from interpolation. Interior points of an interpolated run lie exactly on the straight line
    through both neighbours and have a non-zero slope.
    """
    s = raw.astype(str)
    dec = s.str.split(".").str[1].fillna("").str.len().to_numpy()
    x = pd.to_numeric(raw, errors="coerce").to_numpy(float)
    d2 = np.full(x.size, np.nan)
    d2[1:-1] = x[2:] - 2 * x[1:-1] + x[:-2]
    d1 = np.full(x.size, np.nan)
    d1[1:-1] = x[2:] - x[:-2]
    collinear = np.isclose(d2, 0.0, atol=1e-6) & ~np.isclose(d1, 0.0, atol=1e-9)
    return (dec >= 4) | collinear


def load_ismailia(mask_interpolated: bool = True) -> pd.DataFrame:
    """Ismailia STP (Egypt) 2000-2008 with an aerated lagoon, a facultative pond and a maturation pond.

    Only BOD5 and TSS are stage-specific. The other effluent variables hold one final-effluent value
    that the file replicates over the three stage rows. The Excel serial `DateSerial` is the true
    date, because the `SampleDate` text has day and month swapped.
    """
    df = pd.read_csv(RAW / "ismailia" / "Ismailia_WWTP_monitoring_2000-2008.csv", dtype=str)
    df["date"] = pd.Timestamp("1899-12-30") + pd.to_timedelta(df["DateSerial"].astype(float), unit="D")
    df["Stage"] = df["Stage"].astype(int)
    s1 = df[df.Stage == 1].set_index("date").sort_index()
    shared = {"BOD5_inf": "BOD_0", "TSS_inf": "TSS_0", "VSS_inf": "VSS_0", "Coliform_inf": "FC_0",
              "pH_inf": "pH_0", "DO_inf": "DO_0", "Temp": "T", "Flow": "Q",
              "VSS_eff": "VSS_3", "Coliform_eff": "FC_3", "pH_eff": "pH_3", "DO_eff": "DO_3"}
    raw_cols = {dst: s1[src] for src, dst in shared.items()}
    for st in (1, 2, 3):
        e = df[df.Stage == st].set_index("date").sort_index()
        raw_cols[f"BOD_{st}"] = e["BOD5_eff"]
        raw_cols[f"TSS_{st}"] = e["TSS_eff"]
    out = pd.DataFrame(index=s1.index)
    for name, raw in raw_cols.items():
        x = pd.to_numeric(raw, errors="coerce")
        if mask_interpolated:
            x = x.where(~_interpolation_mask(raw))
        out[name] = x
    out = out.reindex(pd.date_range(out.index.min(), out.index.max(), freq="D"))
    out.index.name = "date"
    return out


UCI_COLS = ("Q-E ZN-E PH-E DBO-E DQO-E SS-E SSV-E SED-E COND-E PH-P DBO-P SS-P SSV-P SED-P COND-P "
            "PH-D DBO-D DQO-D SS-D SSV-D SED-D COND-D PH-S DBO-S DQO-S SS-S SSV-S SED-S COND-S "
            "RD-DBO-P RD-SS-P RD-SED-P RD-DBO-S RD-DQO-S RD-DBO-G RD-DQO-G RD-SS-G RD-SED-G").split()


def load_uci() -> pd.DataFrame:
    """UCI Water Treatment Plant (Bejar and Poch 1993, Spain) 1990-1991.

    Stage 0 is the plant input (E), stage 1 the input to the primary settler (P), stage 2 the primary
    effluent that enters secondary treatment (D) and stage 3 the final output (S). VSS is reported as
    a percentage of SS. The loader drops the RD-* columns. They are removal efficiencies computed from
    BOD, COD, SS and SED, so they would leak the delayed BOD results.
    """
    d = pd.read_csv(RAW / "uci_wtp" / "water-treatment.data", header=None, na_values="?")
    d.columns = ["day"] + list(UCI_COLS)
    d["date"] = pd.to_datetime(d["day"].str[2:], format="%d/%m/%y")
    d = d.set_index("date").sort_index().drop(columns=["day"])
    stage = {"E": 0, "P": 1, "D": 2, "S": 3}
    names = {"DBO": "BOD", "DQO": "COD", "SS": "SS", "SSV": "VSSp", "SED": "SED", "COND": "COND",
             "PH": "pH", "ZN": "ZN"}
    out = pd.DataFrame(index=d.index)
    for c in d.columns:
        if c.startswith("RD-"):
            continue
        var, st = c.split("-")
        out["Q" if var == "Q" else f"{names[var]}_{stage[st]}"] = d[c]
    out = out.reindex(pd.date_range(out.index.min(), out.index.max(), freq="D"))
    out.index.name = "date"
    return out


LOADERS = {"ismailia": load_ismailia, "uci": load_uci}


def dev_test(df: pd.DataFrame, case: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a loaded case into the development block and the reserved test block."""
    t0 = TEST_START[case]
    return df[df.index < t0], df[df.index >= t0]
