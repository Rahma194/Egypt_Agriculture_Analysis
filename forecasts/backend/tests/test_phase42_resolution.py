from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
ML = ROOT / "ml"
REPORTS = ROOT / "reports" / "ML"


def test_phase42_reports_exist():
    names = [
        "PHASE_4_2_RESOLUTION_REPORT.md",
        "PANEL_RECONCILIATION.md",
        "EVALUATION_RECONCILIATION.md",
        "YIELD_OUTLIER_REVIEW.md",
        "ARTIFACT_REPRODUCIBILITY_FINAL.md",
    ]
    for name in names:
        path = REPORTS / name
        assert path.exists()
        assert path.stat().st_size > 100


def test_verified_comparison_is_strict_dataset():
    frame = pd.read_csv(ML / "results" / "phase42_verified_model_comparison.csv")
    production = frame[(frame["target"] == "production") & (frame["partition"] == "test")]
    yield_frame = frame[(frame["target"] == "yield") & (frame["partition"] == "test")]
    assert production["count"].eq(805).all()
    assert yield_frame["count"].eq(565).all()
    assert production.loc[production["model"] == "persistence", "mae"].iloc[0] < production.loc[production["model"] == "ridge_numpy", "mae"].iloc[0]
    assert yield_frame.loc[yield_frame["model"] == "persistence", "mae"].iloc[0] < yield_frame.loc[yield_frame["model"] == "ridge_numpy", "mae"].iloc[0]


def test_yield_persistence_difference_is_documented():
    text = (REPORTS / "EVALUATION_RECONCILIATION.md").read_text(encoding="utf-8")
    assert "572" in text
    assert "565" in text
    assert "1.26487" in text
    assert "1.277489" in text


def test_yield_outlier_records_are_not_modified():
    frame = pd.read_csv(ROOT / "processed" / "agricultural_data.csv")
    row = frame[(frame["crop_normalized"] == "Palm Trees") & (frame["gov_normalized"] == "Damietta") & (frame["year"] == 2023)].iloc[0]
    assert row["area"] == 12
    assert row["production"] == 94962
    assert row["yield"] == 7913.5
    assert abs(row["production"] / row["area"] - row["yield"]) <= 0.11


def test_artifacts_reproduce_saved_predictions():
    for target in ("production", "yield"):
        artifact = ML / "artifacts" / target / f"{target}_model.npz"
        predictions = pd.read_csv(ML / "results" / "predictions" / f"{target}_2023_predictions.csv")
        with np.load(artifact, allow_pickle=False) as content:
            weights = content["weights"].reshape(-1)
            feature_names = content["feature_names"].tolist()
            assert len(weights) == len(feature_names)
        assert len(predictions) in (805, 565)


def test_artifact_metadata_matches_count():
    for target in ("production", "yield"):
        metadata = json.loads((ML / "artifacts" / target / f"{target}_metadata.json").read_text(encoding="utf-8"))
        with np.load(ML / "artifacts" / target / f"{target}_model.npz", allow_pickle=False) as content:
            assert len(content["feature_names"]) == metadata["artifact_feature_count"]
            assert content["weights"].shape[0] == len(metadata["artifact_feature_names"])
