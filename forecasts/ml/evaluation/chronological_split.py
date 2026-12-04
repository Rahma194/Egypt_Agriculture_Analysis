from __future__ import annotations

import pandas as pd


def chronological_split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = frame[frame["year"] <= 2021].copy()
    validation = frame[frame["year"] == 2022].copy()
    test = frame[frame["year"] == 2023].copy()
    return train, validation, test
