from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "processed"


def load_agricultural() -> pd.DataFrame:
    return pd.read_csv(PROCESSED / "agricultural_data.csv")
