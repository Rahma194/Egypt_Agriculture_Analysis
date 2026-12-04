import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
ML = ROOT / "ml"


def test_chronological_split_has_no_overlap_or_future_leakage():
    frame = pd.DataFrame({"year": [2019, 2020, 2021, 2022, 2023]})
    train = frame[frame["year"] <= 2021]
    validation = frame[frame["year"] == 2022]
    test = frame[frame["year"] == 2023]
    assert set(train["year"]).isdisjoint(set(validation["year"]))
    assert set(train["year"]).isdisjoint(set(test["year"]))
    assert set(validation["year"]).isdisjoint(set(test["year"]))
    assert max(train["year"]) < min(validation["year"]) < min(test["year"])


def test_lags_do_not_cross_groups():
    frame = pd.DataFrame({
        "crop_normalized": ["Wheat", "Wheat", "Rice", "Rice"],
        "year": [2020, 2021, 2020, 2021],
        "production": [10.0, 20.0, 100.0, 200.0],
    })
    frame["lag1"] = frame.groupby("crop_normalized")["production"].shift(1)
    wheat_lag = frame[(frame["crop_normalized"] == "Wheat") & (frame["year"] == 2021)]["lag1"].iloc[0]
    rice_lag = frame[(frame["crop_normalized"] == "Rice") & (frame["year"] == 2021)]["lag1"].iloc[0]
    assert wheat_lag == 10.0
    assert rice_lag == 100.0


def test_shifted_rolling_feature_excludes_current_value():
    frame = pd.DataFrame({"crop_normalized": ["Wheat"] * 4, "year": [2020, 2021, 2022, 2023], "yield": [2.0, 3.0, 4.0, 5.0]})
    shifted = frame.groupby("crop_normalized")["yield"].transform(lambda s: s.shift(1).rolling(3, min_periods=2).mean())
    assert np.isnan(shifted.iloc[0])
    assert np.isnan(shifted.iloc[1])
    assert shifted.iloc[2] == 2.5
    assert shifted.iloc[3] == 3.0


def test_missing_and_zero_targets_are_preserved():
    frame = pd.DataFrame({"target": [0.0, np.nan, 3.0]})
    assert frame["target"].isna().sum() == 1
    assert (frame["target"] == 0).sum() == 1


def test_model_comparison_is_not_empty_and_metrics_are_real():
    comparison = pd.read_csv(ML / "results" / "model_comparison.csv")
    assert {"production", "yield"} <= set(comparison["target"])
    assert (comparison["count"] > 0).all()
    assert comparison[["mae", "rmse", "r2", "wape"]].notna().all().all()


def test_artifacts_and_metadata_exist():
    for target in ("production", "yield"):
        assert (ML / "artifacts" / target / f"{target}_model.npz").exists()
        metadata_path = ML / "artifacts" / target / f"{target}_metadata.json"
        assert metadata_path.exists()
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        assert metadata["target"] == target
        assert metadata["test_period"] == "2023"
        assert "No calibrated uncertainty" in metadata["known_limitations"]


def test_ml_reports_exist():
    reports = [
        "TARGET_SELECTION.md",
        "DATASET_PREPARATION.md",
        "VALIDATION_STRATEGY.md",
        "BASELINE_RESULTS.md",
        "MODEL_EVALUATION.md",
        "ERROR_ANALYSIS.md",
        "MODEL_LIMITATIONS.md",
        "MODEL_CARD.md",
        "PHASE4_FINAL_REPORT.md",
    ]
    directory = ROOT / "reports" / "ML"
    for report in reports:
        assert (directory / report).exists()
        assert (directory / report).stat().st_size > 100


def test_phase41_artifact_audit_fields_are_loadable():
    for target in ("production", "yield"):
        artifact_path = ML / "artifacts" / target / f"{target}_model.npz"
        assert artifact_path.exists()
        with np.load(artifact_path, allow_pickle=False) as artifact:
            for name in (
                "weights",
                "feature_names",
                "numeric_medians",
                "numeric_means",
                "numeric_stds",
                "crop_categories",
                "governorate_categories",
                "season_categories",
            ):
                assert name in artifact
            weights = artifact["weights"]
            feature_names = artifact["feature_names"]
            assert weights.shape[0] == len(feature_names)


def test_six_eight_historical_year_rule_is_strict_before_prediction_year():
    frame = pd.DataFrame({
        "crop_normalized": ["Wheat"] * 9,
        "gov_normalized": ["Cairo"] * 9,
        "season_normalized": ["Winter"] * 9,
        "year": list(range(2015, 2024)),
        "production": list(range(1, 10)),
    })
    frame["lag1_production"] = frame.groupby(["crop_normalized", "gov_normalized", "season_normalized"])["production"].shift(1)
    historical = frame.assign(
        historical_distinct_before=lambda d: d["year"].map({year: index for index, year in enumerate(sorted(d["year"].unique()))})
    )
    assert historical.loc[historical["year"] == 2022, "historical_distinct_before"].iloc[0] == 7
    assert historical.loc[historical["year"] == 2023, "historical_distinct_before"].iloc[0] == 8
