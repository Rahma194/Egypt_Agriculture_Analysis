from __future__ import annotations

import pandas as pd


GROUP_KEYS = ["crop_normalized", "gov_normalized", "season_normalized"]


def build_panel(target: str, source: pd.DataFrame, eligible_min_years: int = 8) -> pd.DataFrame:
    frame = source.copy()
    if target not in frame.columns:
        raise KeyError(target)

    frame = frame.sort_values(GROUP_KEYS + ["year"])
    for lag in (1, 2, 3):
        frame[f"lag{lag}_{target}"] = frame.groupby(GROUP_KEYS, dropna=False)[target].shift(lag)
    frame[f"rolling3_{target}"] = (
        frame.groupby(GROUP_KEYS, dropna=False)[target]
        .transform(lambda s: s.shift(1).rolling(3, min_periods=2).mean())
    )
    frame[f"rolling_std_{target}"] = (
        frame.groupby(GROUP_KEYS, dropna=False)[target]
        .transform(lambda s: s.shift(1).rolling(3, min_periods=2).std())
    )
    frame[f"historical_mean_{target}"] = (
        frame.groupby(GROUP_KEYS, dropna=False)[target]
        .transform(lambda s: s.shift(1).expanding(min_periods=1).mean())
    )

    frame = frame.dropna(subset=[f"lag1_{target}", f"lag2_{target}", f"historical_mean_{target}", target])
    eligible_rows = []
    for _, group in frame.groupby(GROUP_KEYS, sort=False, dropna=False):
        group = group.sort_values("year")
        distinct_before = []
        seen = set()
        for year in group["year"]:
            distinct_before.append(len(seen))
            seen.add(int(year))
        group["_historical_distinct_years"] = distinct_before
        eligible_rows.append(group[group["_historical_distinct_years"] >= eligible_min_years])
    if eligible_rows:
        frame = pd.concat(eligible_rows, ignore_index=True)
    frame = frame.drop(columns=["_historical_distinct_years"], errors="ignore")
    return frame
