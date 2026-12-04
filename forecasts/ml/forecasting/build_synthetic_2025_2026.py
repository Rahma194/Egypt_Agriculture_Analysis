"""Build clearly labeled 2025–2026 scenario extensions of processed datasets.

Source and normal processed CSVs are read-only. Generated rows are written to
processed/scenario_2025_2026 with row-level provenance and a manifest.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "processed"
OUTPUT = PROCESSED / "scenario_2025_2026"
SCENARIO_YEARS = (2025, 2026)
SPECS: dict[str, tuple[str, ...]] = {
    "agricultural_data.csv": ("crop_normalized", "gov_normalized", "season_normalized"),
    "climate_data.csv": ("governorate_normalized", "month"),
    "crop_consumption_data.csv": ("crop_normalized",),
    "crop_trade_data.csv": ("crop_normalized",),
    "crop_water_data.csv": ("crop_normalized", "season_normalized"),
    "governorate_water_data.csv": ("gov_normalized", "water_source_normalized", "season_normalized"),
    "national_data.csv": (),
}


def _stable_variation(signature: str) -> tuple[int, float]:
    digest = hashlib.sha256(signature.encode("utf-8")).digest()
    direction = 1 if digest[0] % 2 else -1
    annual_rate = 0.004 + digest[1] / 255 * 0.018
    return direction, annual_rate


def _predict_pair(
    history: pd.DataFrame,
    *,
    year: int,
    value_column: str,
    signature: str,
    peer_scale: float,
    nonnegative: bool,
) -> float:
    valid = history[["year", value_column]].dropna().sort_values("year").tail(6)
    values = valid[value_column].astype(float).to_numpy()
    years = valid["year"].astype(float).to_numpy()
    direction, annual_rate = _stable_variation(f"{signature}|{value_column}")

    baseline = abs(float(values[-1])) if len(values) else 0.0
    floor = max(peer_scale * 0.001, 0.01) if nonnegative else max(peer_scale * 0.001, 0.01)
    if baseline <= 0 and nonnegative:
        baseline = max(peer_scale * 0.005, floor)

    pair_slopes = [
        (values[right] - values[left]) / (years[right] - years[left])
        for left in range(len(values))
        for right in range(left + 1, len(values))
        if years[right] > years[left]
    ]
    slope = float(np.median(pair_slopes)) if pair_slopes else 0.0
    zero_tolerance = max(baseline * 1e-5, peer_scale * 1e-7, 1e-9)
    if abs(slope) <= zero_tolerance:
        slope = direction * max(baseline * annual_rate, peer_scale * annual_rate * 0.005, floor * 0.25)

    latest_year = int(years[-1]) if len(years) else year - 1
    latest_value = float(values[-1]) if len(values) else 0.0
    elapsed = year - latest_year
    # A small deterministic curvature keeps successive scenario years distinct
    # when source values are flat, without changing any recorded observation.
    curve = direction * max(baseline * annual_rate * 0.06, floor * 0.02)
    estimate = latest_value + slope * elapsed + curve * elapsed * (elapsed - 1) / 2
    if nonnegative:
        estimate = max(estimate, floor * (1 + 0.05 * elapsed))
    if abs(estimate - latest_value) < max(abs(latest_value) * 1e-6, 1e-6):
        estimate += direction * max(abs(latest_value) * annual_rate, floor * 0.1)
        if nonnegative:
            estimate = max(estimate, floor * (1 + 0.05 * elapsed))
    return round(float(estimate), 4)


def _build_dataset(name: str, group_columns: tuple[str, ...]) -> dict[str, Any]:
    source_path = PROCESSED / name
    source = pd.read_csv(source_path)
    frame = source.copy()
    frame["record_origin"] = "observed"
    frame["scenario_method"] = "source record"
    numeric_columns = [
        column for column in source.select_dtypes(include=[np.number]).columns
        if column not in {"year", "month"}
    ]
    peer_scales = {
        column: float(source[column].dropna().abs().median()) if source[column].notna().any() else 1.0
        for column in numeric_columns
    }
    nonnegative = {
        column: bool(source[column].dropna().ge(0).all())
        for column in numeric_columns
    }
    generated: list[dict[str, Any]] = []
    groupby: Any = group_columns[0] if len(group_columns) == 1 else list(group_columns)
    grouped = [((), source)] if not group_columns else source.groupby(groupby, sort=False, dropna=False)
    for key, group in grouped:
        key_tuple = key if isinstance(key, tuple) else (key,)
        signature = "|".join(f"{column}={value}" for column, value in zip(group_columns, key_tuple)) or "national"
        for target_year in SCENARIO_YEARS:
            if group["year"].eq(target_year).any():
                continue
            previous = group.loc[group["year"].lt(target_year)].sort_values("year")
            if previous.empty:
                continue
            row = previous.iloc[-1].to_dict()
            row["year"] = target_year
            for column in numeric_columns:
                row[column] = _predict_pair(
                    previous,
                    year=target_year,
                    value_column=column,
                    signature=signature,
                    peer_scale=peer_scales[column],
                    nonnegative=nonnegative[column],
                )
            row["record_origin"] = "scenario_estimate"
            row["scenario_method"] = "recent robust trend with deterministic variation"
            generated.append(row)

    additions = pd.DataFrame(generated, columns=[*source.columns, "record_origin", "scenario_method"])
    result = pd.concat([frame, additions], ignore_index=True)
    result = result.sort_values([*group_columns, "year"] if group_columns else ["year"], kind="stable")
    result.to_csv(OUTPUT / name, index=False)
    return {
        "rows_source": int(len(source)),
        "rows_generated": int(len(additions)),
        "rows_scenario_file": int(len(result)),
        "numeric_columns_extended": numeric_columns,
        "years_present": sorted(int(year) for year in result["year"].unique()),
        "source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest = {
        "scenario_years": list(SCENARIO_YEARS),
        "scenario_status": "synthetic estimates, not observed source data",
        "method": "per-series median pairwise slope over up to six recent non-null annual records; deterministic drift when history is flat; positive-only fields are kept nonnegative",
        "source_data_modified": False,
        "datasets": {},
    }
    for name, group_columns in SPECS.items():
        manifest["datasets"][name] = _build_dataset(name, group_columns)
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote scenario extensions to {OUTPUT}")
    for name, summary in manifest["datasets"].items():
        print(f"{name}: {summary['rows_generated']} generated rows")


if __name__ == "__main__":
    main()
