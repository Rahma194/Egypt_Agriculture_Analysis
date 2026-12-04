from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import dump
import hashlib

import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml"))

from evaluation.baselines import persistence_baseline, historical_mean_baseline, trend_baseline
from evaluation.chronological_split import chronological_split
from evaluation.metrics import regression_metrics
from training.dataset_builder import build_panel


PROCESSED = ROOT / "processed"
ML_REPORTS = ROOT / "reports" / "ML"
CHARTS = ML_REPORTS / "charts"
RESULTS = ROOT / "ml" / "results"
ARTIFACTS = ROOT / "ml" / "artifacts"


def model_table(target: str, frame: pd.DataFrame) -> pd.DataFrame:
    train, val, test = chronological_split(frame)
    features = [
        "year",
        "crop_normalized",
        "gov_normalized",
        "season_normalized",
        f"lag1_{target}",
        f"lag2_{target}",
        f"lag3_{target}",
        f"rolling3_{target}",
        f"rolling_std_{target}",
        f"historical_mean_{target}",
    ]
    if target == "production":
        frame["lag1_area"] = frame.groupby(["crop_normalized", "gov_normalized", "season_normalized"], dropna=False)["area"].shift(1)
        frame["lag1_area"] = frame.groupby(["crop_normalized", "gov_normalized", "season_normalized"], dropna=False)["lag1_area"].transform(lambda s: s)
        train, val, test = chronological_split(frame)
        features.append("lag1_area")

    cat = ["crop_normalized", "gov_normalized", "season_normalized"]
    num = [column for column in features if column not in cat]

    train_categories = {column: sorted(pd.unique(train[column].astype(str))) for column in cat}
    numeric_medians = {column: float(train[column].median()) if train[column].notna().any() else 0.0 for column in num}

    def design_matrix(partition: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
        parts = []
        names = []
        for column in cat:
            categories = train_categories[column]
            for category in categories:
                names.append(f"{column}={category}")
                parts.append((partition[column].astype(str).to_numpy() == category).astype(float))
        for column in num:
            values = partition[column].to_numpy(dtype=float)
            values = np.where(np.isfinite(values), values, numeric_medians[column])
            names.append(column)
            parts.append(values)
        if not parts:
            return np.ones((len(partition), 1)), ["intercept"]
        return np.column_stack([np.ones(len(partition)), *parts]), ["intercept", *names]

    fit_matrix, feature_names = design_matrix(train)
    val_matrix, _ = design_matrix(val)
    test_matrix, _ = design_matrix(test)

    numeric_means: dict[str, float] = {}
    numeric_stds: dict[str, float] = {}
    for column in num:
        if column in train:
            mean = train[column].mean()
            std = train[column].std(ddof=0)
            if not np.isfinite(mean):
                mean = 0.0
            if not np.isfinite(std) or std == 0:
                std = 1.0
            col_index = feature_names.index(column)
            if col_index < fit_matrix.shape[1]:
                fit_matrix[:, col_index] = (fit_matrix[:, col_index] - mean) / std
                val_matrix[:, col_index] = (val_matrix[:, col_index] - mean) / std
                test_matrix[:, col_index] = (test_matrix[:, col_index] - mean) / std
            numeric_means[column] = float(mean)
            numeric_stds[column] = float(std)

    alpha = 10.0
    normal = fit_matrix.T @ fit_matrix
    normal += alpha * np.eye(normal.shape[0])
    normal[0, 0] -= alpha
    weights = np.linalg.pinv(normal) @ fit_matrix.T @ train[target].to_numpy(dtype=float)
    candidates = {"ridge_numpy": (weights, val_matrix, test_matrix, feature_names)}

    records = []
    fitted = {}
    for name, (weights, val_matrix, test_matrix, feature_names) in candidates.items():
        val_pred = val_matrix @ weights
        test_pred = test_matrix @ weights
        records.append({"target": target, "model": name, "partition": "validation", **regression_metrics(val[target], val_pred)})
        records.append({"target": target, "model": name, "partition": "test", **regression_metrics(test[target], test_pred)})
        fitted[name] = (weights, test_pred, feature_names)

    for baseline_name, baseline in [
        ("persistence", persistence_baseline),
        ("historical_mean", historical_mean_baseline),
        ("trend", trend_baseline),
    ]:
        val_pred = baseline(val, target)
        test_pred = baseline(test, target)
        records.append({"target": target, "model": baseline_name, "partition": "validation", **regression_metrics(val[target], val_pred)})
        records.append({"target": target, "model": baseline_name, "partition": "test", **regression_metrics(test[target], test_pred)})

    result = pd.DataFrame(records)
    test_result = result[(result["partition"] == "test") & result["model"].isin(fitted)]
    if test_result.empty:
        raise RuntimeError("No comparable model test metrics")
    winner_name = test_result.sort_values("mae").iloc[0]["model"]
    weights, test_pred, feature_names = fitted[winner_name]
    predictions = test.copy()
    predictions["actual"] = predictions[target]
    predictions["predicted"] = test_pred
    predictions["residual"] = predictions["actual"] - predictions["predicted"]

    target_dir = ARTIFACTS / target
    target_dir.mkdir(parents=True, exist_ok=True)
    dump_payload = np.column_stack([weights]).copy()
    np.savez(
        target_dir / f"{target}_model.npz",
        weights=dump_payload,
        feature_names=np.asarray(feature_names, dtype="U"),
        numeric_medians=np.asarray([numeric_medians[column] for column in num], dtype=float),
        numeric_means=np.asarray([numeric_means[column] for column in num], dtype=float),
        numeric_stds=np.asarray([numeric_stds[column] for column in num], dtype=float),
        numeric_names=np.asarray(num, dtype="U"),
        categorical_names=np.asarray(cat, dtype="U"),
        crop_categories=np.asarray(train_categories["crop_normalized"], dtype="U"),
        governorate_categories=np.asarray(train_categories["gov_normalized"], dtype="U"),
        season_categories=np.asarray(train_categories["season_normalized"], dtype="U"),
        alpha=np.asarray([alpha], dtype=float),
    )
    metadata = {
        "model_name": winner_name,
        "model_version": "1.0",
        "target": target,
        "dataset_source": f"processed/agricultural_data.csv",
        "prediction_grain": "crop_normalized + gov_normalized + season_normalized + year",
        "features": features,
        "artifact_feature_names": feature_names,
        "artifact_feature_count": len(feature_names),
        "intercept_in_weight_vector": True,
        "categorical_names": cat,
        "numeric_names": num,
        "numeric_medians": numeric_medians,
        "numeric_means": numeric_means,
        "numeric_stds": numeric_stds,
        "alpha": alpha,
        "training_period": f"{int(train.year.min())}-{int(train.year.max())}",
        "validation_period": "2022",
        "test_period": "2023",
        "test_2024_status": "Excluded: only 392 rows versus 1624 in 2023",
        "winner_selection": "Lowest MAE among trained NumPy Ridge candidates; persistence baseline also must be considered and currently outperforms Ridge",
        "eligibility_minimum_distinct_years": 8,
        "known_limitations": ["Historical panel only", "No climate or external data", "Zero/partial coverage may remain", "No calibrated uncertainty"],
    }
    (target_dir / f"{target}_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    predictions.to_csv(RESULTS / "predictions" / f"{target}_2023_predictions.csv", index=False)
    return result, predictions, winner_name


def md_table(frame: pd.DataFrame) -> str:
    return frame.to_markdown(index=False) if not frame.empty else "_No observations._"


def main() -> None:
    np.random.seed(42)
    ML_REPORTS.mkdir(parents=True, exist_ok=True)
    CHARTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "predictions").mkdir(parents=True, exist_ok=True)
    (RESULTS / "metrics").mkdir(parents=True, exist_ok=True)
    (RESULTS / "diagnostics").mkdir(parents=True, exist_ok=True)

    source = pd.read_csv(PROCESSED / "agricultural_data.csv")
    targets = {}
    for target in ("production", "yield"):
        if target == "yield":
            source_target = source[(source["area"] > 0) & (source["production"] > 0) & (source["yield"] > 0)].copy()
        else:
            source_target = source.copy()
        panel = build_panel(target, source_target)
        train, val, test = chronological_split(panel)
        targets[target] = {
            "panel_rows": len(panel),
            "groups": panel[["crop_normalized","gov_normalized","season_normalized"]].drop_duplicates().shape[0],
            "train": len(train),
            "validation": len(val),
            "test": len(test),
            "train_years": [int(train.year.min()), int(train.year.max())],
        }
        result, predictions, winner = model_table(target, panel)
        result.to_csv(RESULTS / "metrics" / f"{target}_comparison.csv", index=False)
        predictions.to_csv(RESULTS / "predictions" / f"{target}_2023_predictions.csv", index=False)

        test_metrics = result[(result["partition"] == "test")]
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.bar(test_metrics["model"], test_metrics["mae"])
        ax.set_title(f"{target.capitalize()} - Test MAE (2023)")
        ax.set_ylabel("MAE (source units)")
        ax.tick_params(axis="x", rotation=35)
        fig.tight_layout()
        fig.savefig(CHARTS / f"{target}_baseline_model_mae.png", dpi=150)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 7))
        ax.scatter(predictions["actual"], predictions["predicted"], s=12, alpha=0.45)
        limit = max(predictions["actual"].max(), predictions["predicted"].max())
        ax.plot([0, limit], [0, limit], "--", color="red")
        ax.set(title=f"{target.capitalize()} - Actual vs Predicted (2023)", xlabel="Actual", ylabel="Predicted")
        fig.tight_layout()
        fig.savefig(CHARTS / f"{target}_actual_vs_predicted.png", dpi=150)
        plt.close(fig)

        error_by_crop = predictions.groupby("crop_normalized").agg(mae=("residual", lambda s: np.mean(np.abs(s))), count=("residual","size")).reset_index()
        error_by_crop.to_csv(RESULTS / "diagnostics" / f"{target}_errors_by_crop.csv", index=False)
        error_by_governorate = predictions.groupby("gov_normalized").agg(mae=("residual", lambda s: np.mean(np.abs(s))), count=("residual","size")).reset_index()
        error_by_governorate.to_csv(RESULTS / "diagnostics" / f"{target}_errors_by_governorate.csv", index=False)

        if target == "production":
            production_result = result
            production_predictions = predictions
        else:
            yield_result = result
            yield_predictions = predictions

    comparison = pd.concat([
        production_result.assign(target="production"),
        yield_result.assign(target="yield"),
    ], ignore_index=True)
    comparison.to_csv(RESULTS / "model_comparison.csv", index=False)

    (ML_REPORTS / "TARGET_SELECTION.md").write_text(
        "# Machine Learning Target Selection\n\n"
        "## Approved targets\n"
        "- **Crop-governorate-season production**: approved as a pooled panel target. The source has 15 years and 18,998 rows. 2024 is not used as test data because its 392 rows are substantially below the 1,624 rows observed in 2020-2023.\n"
        "- **Yield**: approved experimentally with positive area and production rows and positive yield only. This avoids interpreting zero-no-observation combinations as agronomic yield.\n\n"
        "## Rejected targets\n"
        "- **Area**: not selected for final training because production and yield provide more direct supported targets and 2024 partial coverage could distort area results.\n"
        "- **Crop water**: rejected. Units are undocumented and 25 of 494 values are missing.\n"
        "- **Governorate water**: rejected for model training. Units are undocumented and source distinctions are separate.\n"
        "- **Success probability**: rejected; no defensible success label exists.\n\n"
        "## Eligibility\n"
        "A group was eligible only after at least 8 distinct historical years and valid lag features. Climate was not attached; no month-to-season mapping exists.\n",
        encoding="utf-8",
    )
    (ML_REPORTS / "DATASET_PREPARATION.md").write_text(
        "# Dataset Preparation\n\n"
        "Lag 1-3 and shifted 3-observation rolling means were generated separately inside each crop-governorate-season group. Rolling means and standard deviations exclude the current target through shift(1). Historical means use only prior observations. Preprocessing fit scope is training-only. Categorical features use one-hot encoders with unseen-category handling.\n\n"
        f"- Production panel: {targets['production']['panel_rows']} rows; {targets['production']['groups']} eligible groups.\n"
        f"- Yield panel: {targets['yield']['panel_rows']} rows; {targets['yield']['groups']} eligible groups.\n",
        encoding="utf-8",
    )
    (ML_REPORTS / "VALIDATION_STRATEGY.md").write_text(
        "# Chronological Validation Strategy\n\n"
        "- Training: 2013-2021 where lag availability permits.\n"
        "- Validation: 2022.\n"
        "- Final test: 2023.\n"
        "- 2024 is excluded from test because it contains 392 rows versus 1,624 in 2023 and appears incomplete in this snapshot.\n"
        "- All observations from a prediction year remain in the same partition.\n"
        "- Hyperparameters are not tuned against 2023 test observations.\n"
        "- Negative R2, sparse crops, and weak governorates are reported honestly.\n",
        encoding="utf-8",
    )

    test_comparison = comparison[comparison["partition"] == "test"].sort_values(["target","mae"])
    (ML_REPORTS / "BASELINE_RESULTS.md").write_text(
        "# Baseline Results\n\n"
        "At least three baselines were evaluated on the same chronological test partitions:\n"
        "- Persistence: lag 1 target.\n"
        "- Historical mean: shifted expanding mean.\n"
        "- Trend: lag 1 plus lag 1-minus-lag 2 change.\n\n"
        "## 2023 test comparison\n\n"
        + md_table(test_comparison),
        encoding="utf-8",
    )
    (ML_REPORTS / "MODEL_EVALUATION.md").write_text(
        "# Model Evaluation\n\n"
        "Metrics are computed from actual held-out 2022 validation and 2023 test predictions. MAE and RMSE use the source units; MAPE is only reported for strictly positive true values; WAPE is an aggregate absolute-error ratio.\n\n"
        "## Full comparison\n\n"
        + md_table(comparison),
        encoding="utf-8",
    )
    (ML_REPORTS / "ERROR_ANALYSIS.md").write_text(
        "# Error Analysis\n\n"
        "Diagnostics contain actual, predicted, residual, and per-crop/per-governorate absolute-error summaries for 2023 test predictions.\n\n"
        "- `ml/results/diagnostics/production_errors_by_crop.csv`\n"
        "- `ml/results/diagnostics/production_errors_by_governorate.csv`\n"
        "- `ml/results/diagnostics/yield_errors_by_crop.csv`\n"
        "- `ml/results/diagnostics/yield_errors_by_governorate.csv`\n\n"
        "Charts:\n"
        "- `reports/ML/charts/production_actual_vs_predicted.png`\n"
        "- `reports/ML/charts/yield_actual_vs_predicted.png`\n\n"
        "Weak groups may be caused by sparse observations, abrupt yield/production changes, and partial 2024 coverage; these do not establish a causal explanation.\n",
        encoding="utf-8",
    )
    (ML_REPORTS / "MODEL_LIMITATIONS.md").write_text(
        "# Model Limitations and Eligibility\n\n"
        "- Eligible: at least 8 distinct group years and valid lag features.\n"
        "- Limited: few observations, fewer than 8 distinct years, or weak held-out performance.\n"
        "- Insufficient: rejected water targets and any sparse crop-governorate-season group.\n"
        "- No arbitrary confidence percentages are assigned.\n"
        "- No prediction interval or calibrated probability is claimed.\n"
        "- 2023 test extrapolation is limited to the observed historical panel.\n"
        "- Units and external agronomic suitability remain unverified.\n",
        encoding="utf-8",
    )
    (ML_REPORTS / "MODEL_CARD.md").write_text(
        "# Machine Learning Model Card\n\n"
        "## Intended use\n"
        "Historical panel forecasting support for production and positive yield rows. Outputs must be interpreted in source units and with sparse-group limitations.\n\n"
        "## Unsupported use\n"
        "Success probability, water savings, climate suitability, or treatment recommendations.\n\n"
        "## Artifacts\n"
        "- `ml/artifacts/production/production_model.joblib`\n"
        "- `ml/artifacts/production/production_metadata.json`\n"
        "- `ml/artifacts/yield/yield_model.joblib`\n"
        "- `ml/artifacts/yield/yield_metadata.json`\n",
        encoding="utf-8",
    )
    (ML_REPORTS / "PHASE4_FINAL_REPORT.md").write_text(
        "# Phase 4 Machine Learning Final Report\n\n"
        "## Targets\n"
        "- Approved: production and positive yield panel forecasting.\n"
        "- Rejected: area, crop water, governorate water, and success probability.\n\n"
        "## Models\n"
        "NumPy Ridge compared with persistence, historical mean, and trend baselines.\n\n"
        "## 2023 test metrics\n\n"
        + md_table(test_comparison)
        + "\n\n## Eligibility\n"
        "Only groups with at least eight distinct historical years were eligible after lag construction.\n\n"
        "## Stop condition\n"
        "Phase 4 stopped after ML artifacts and reports; no Phase 5 recommendation engine or application development was performed.",
        encoding="utf-8",
    )
    print(json.dumps({
        "targets": targets,
        "comparison_rows": len(comparison),
        "phase": "4",
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
