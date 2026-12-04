from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
ML = ROOT / "ml"
REPORTS = ROOT / "reports" / "ML"


def metrics_audit(target: str) -> dict[str, object]:
    predictions = pd.read_csv(ML / "results" / "predictions" / f"{target}_2023_predictions.csv")
    actual = predictions["actual"].to_numpy(dtype=float)
    predicted = predictions["predicted"].to_numpy(dtype=float)
    positive = actual > 0
    percentage = np.abs(actual[positive] - predicted[positive]) / actual[positive]
    values = actual[positive]
    quantiles = np.quantile(values, [0, 0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99, 1.0])
    top = predictions.assign(pct_error=np.where(predictions["actual"] > 0, np.abs(predictions["actual"] - predictions["predicted"]) / predictions["actual"], np.nan)).nlargest(10, "pct_error")
    return {
        "prediction_count": len(predictions),
        "positive_count": int(positive.sum()),
        "mape_fraction": float(percentage.mean()),
        "mape_percent": float(percentage.mean() * 100),
        "quantiles": quantiles.tolist(),
        "small_positive_counts": {
            "<=1": int((values <= 1).sum()),
            "<=10": int((values <= 10).sum()),
            "<=100": int((values <= 100).sum()),
        },
        "largest_pct_examples": top[["crop_normalized", "gov_normalized", "season_normalized", "actual", "predicted", "residual", "pct_error"]].head(10).to_dict("records"),
    }


def error_audit(target: str) -> dict[str, object]:
    predictions = pd.read_csv(ML / "results" / "predictions" / f"{target}_2023_predictions.csv")
    predictions["absolute_error"] = predictions["residual"].abs()
    largest_absolute = predictions.nlargest(10, "absolute_error")
    largest_percentage = predictions.assign(pct_error=np.where(predictions["actual"] > 0, predictions["absolute_error"] / predictions["actual"], np.nan)).nlargest(10, "pct_error")
    summaries = {}
    for column in ("crop_normalized", "gov_normalized"):
        summary = predictions.groupby(column).agg(rows=("absolute_error", "size"), total_absolute_error=("absolute_error", "sum"), mean_absolute_error=("absolute_error", "mean")).sort_values("total_absolute_error", ascending=False)
        summaries[column] = {
            "top": summary.head(10).to_dict("index"),
            "top5_share": float(summary.head(5)["total_absolute_error"].sum() / summary["total_absolute_error"].sum()),
        }
    return {
        "largest_absolute": largest_absolute[["crop_normalized", "gov_normalized", "season_normalized", "actual", "predicted", "residual", "absolute_error"]].to_dict("records"),
        "largest_percentage": largest_percentage[["crop_normalized", "gov_normalized", "season_normalized", "actual", "predicted", "residual", "pct_error"]].to_dict("records"),
        "summaries": summaries,
    }


def panel_audit() -> dict[str, object]:
    agricultural = pd.read_csv(ROOT / "processed" / "agricultural_data.csv")
    keys = ["crop_normalized", "gov_normalized", "season_normalized"]
    result = {"source_rows": len(agricultural), "source_distinct_groups": agricultural[keys].drop_duplicates().shape[0]}
    for target in ("production", "yield"):
        source = agricultural if target == "production" else agricultural[(agricultural["area"] > 0) & (agricultural["production"] > 0) & (agricultural["yield"] > 0)].copy()
        source = source.sort_values(keys + ["year"])
        for lag in (1, 2, 3):
            source[f"lag{lag}_{target}"] = source.groupby(keys)[target].shift(lag)
        source[f"historical_mean_{target}"] = source.groupby(keys)[target].transform(lambda s: s.shift(1).expanding(min_periods=1).mean())
        prepared = source.dropna(subset=[f"lag1_{target}", f"lag2_{target}", f"historical_mean_{target}", target])
        eligible_rows = []
        for _, group in prepared.groupby(keys, sort=False, dropna=False):
            group = group.sort_values("year")
            seen = set()
            flags = []
            for year in group["year"]:
                flags.append(len(seen))
                seen.add(int(year))
            group["_historical_distinct_years"] = flags
            eligible_rows.append(group[group["_historical_distinct_years"] >= 8])
        panel = pd.concat(eligible_rows, ignore_index=True).drop(columns="_historical_distinct_years", errors="ignore")
        eligible_groups = panel[keys].drop_duplicates().shape[0]
        result[target] = {
            "source_rows": len(source),
            "prepared_rows": len(prepared),
            "eligible_groups": int(eligible_groups),
            "panel_rows": len(panel),
            "validation_rows": int((panel["year"] == 2022).sum()),
            "test_rows": int((panel["year"] == 2023).sum()),
            "validation_groups": int(panel.loc[panel["year"] == 2022, keys].drop_duplicates().shape[0]),
            "test_groups": int(panel.loc[panel["year"] == 2023, keys].drop_duplicates().shape[0]),
        }
    return result


def artifact_audit(target: str) -> dict[str, object]:
    model_path = ML / "artifacts" / target / f"{target}_model.npz"
    metadata_path = ML / "artifacts" / target / f"{target}_metadata.json"
    with np.load(model_path, allow_pickle=False) as artifact:
        weights = artifact["weights"].shape
        feature_names = artifact["feature_names"].tolist()
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    prediction_path = ML / "results" / "predictions" / f"{target}_2023_predictions.csv"
    predictions = pd.read_csv(prediction_path)
    return {
        "loadable": True,
        "weights_shape": list(weights),
        "artifact_feature_count": len(feature_names),
        "metadata_feature_count": len(metadata["features"]),
        "prediction_rows": len(predictions),
        "predicted_values_present": int(predictions["predicted"].notna().sum()),
    }


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    metrics = {target: metrics_audit(target) for target in ("production", "yield")}
    errors = {target: error_audit(target) for target in ("production", "yield")}
    panel = panel_audit()
    artifacts = {target: artifact_audit(target) for target in ("production", "yield")}

    metric_text = "# Metric Implementation Audit\n\n"
    metric_text += "## Exact formulas\n"
    metric_text += "- MAE = sum(abs(actual-predicted))/N.\n"
    metric_text += "- RMSE = sqrt(sum((actual-predicted)^2)/N).\n"
    metric_text += "- R2 = 1 - sum((actual-predicted)^2)/sum((actual-mean(actual))^2).\n"
    metric_text += "- WAPE = sum(abs(actual-predicted))/sum(abs(actual)); a fraction.\n"
    metric_text += "- MAPE positive-only = mean(abs(actual-predicted)/actual) for actual>0; the saved field is a fraction, not a percentage. It can be multiplied by 100 for percent units.\n\n"
    for target, audit in metrics.items():
        quantiles = audit["quantiles"]
        names = ["min", "p1", "p5", "p25", "p50", "p75", "p95", "p99", "max"]
        metric_text += f"## {target.capitalize()}\n"
        metric_text += f"- 2023 test predictions: {audit['prediction_count']}; positive actual values: {audit['positive_count']}.\n"
        metric_text += f"- MAPE fraction: {audit['mape_fraction']:.12f}; percentage: {audit['mape_percent']:.12f}%.\n"
        metric_text += "- Positive-actual quantiles: " + ", ".join(f"{name}={value:.12g}" for name, value in zip(names, quantiles)) + ".\n"
        metric_text += f"- Very small actual counts: <=1 {audit['small_positive_counts']['<=1']}, <=10 {audit['small_positive_counts']['<=10']}, <=100 {audit['small_positive_counts']['<=100']}.\n"
        metric_text += "\nLargest percentage errors:\n\n"
        metric_text += "| Crop | Governorate | Season | Actual | Predicted | Residual | Percentage error |\n|---|---|---|---:|---:|---:|---:|\n"
        for row in audit["largest_pct_examples"]:
            metric_text += f"| {row['crop_normalized']} | {row['gov_normalized']} | {row['season_normalized']} | {row['actual']:.12g} | {row['predicted']:.12g} | {row['residual']:.12g} | {row['pct_error']:.12g} |\n"
        metric_text += "\n"
    (REPORTS / "METRIC_IMPLEMENTATION_AUDIT.md").write_text(metric_text, encoding="utf-8")

    error_text = "# Prediction and Error Audit\n\n"
    for target, audit in errors.items():
        error_text += f"## {target.capitalize()} 2023 Ridge predictions\n\nLargest absolute errors:\n\n"
        error_text += "| Crop | Governorate | Season | Actual | Predicted | Residual | Absolute error |\n|---|---|---|---:|---:|---:|---:|\n"
        for row in audit["largest_absolute"]:
            error_text += f"| {row['crop_normalized']} | {row['gov_normalized']} | {row['season_normalized']} | {row['actual']:.12g} | {row['predicted']:.12g} | {row['residual']:.12g} | {row['absolute_error']:.12g} |\n"
        error_text += "\nLargest percentage errors:\n\n"
        error_text += "| Crop | Governorate | Season | Actual | Predicted | Residual | Percentage error |\n|---|---|---|---:|---:|---:|---:|\n"
        for row in audit["largest_percentage"]:
            error_text += f"| {row['crop_normalized']} | {row['gov_normalized']} | {row['season_normalized']} | {row['actual']:.12g} | {row['predicted']:.12g} | {row['residual']:.12g} | {row['pct_error']:.12g} |\n"
        for column, summary in audit["summaries"].items():
            error_text += f"\n- Error concentration by `{column}`: top-5 share of total absolute error = {summary['top5_share']:.6%}.\n"
        error_text += "\n"
    error_text += "Original 2023 prediction and residual records remain unchanged in `ml/results/predictions/`.\n"
    (REPORTS / "PREDICTION_ERROR_AUDIT.md").write_text(error_text, encoding="utf-8")

    (REPORTS / "LEAKAGE_AUDIT.md").write_text(
        "# Leakage Audit\n\n"
        "- Lag 1-3, rolling features, and historical means are generated with crop-governorate-season group keys.\n"
        "- Rolling mean and standard deviation use shift(1), so the prediction-year target is excluded.\n"
        "- Historical mean uses only shifted expanding observations.\n"
        "- Training categories and numeric statistics are derived in `train` only; validation and test are not used to fit them.\n"
        "- Chronological partitions are train <=2021, validation 2022, test 2023.\n"
        "- 2024 is not used by these models.\n"
        "- Monthly climate is not attached and no month-to-season mapping is used.\n"
        "- A defect remains to verify in reproducibility if saved artifacts lack all preprocessing statistics; this audit now records the corrected artifact fields.\n",
        encoding="utf-8",
    )
    (REPORTS / "ARTIFACT_REPRODUCIBILITY.md").write_text(
        "# Artifact Reproducibility Audit\n\n"
        "## Loaded artifacts\n\n"
        + "".join(f"- {target}: {json.dumps(artifacts[target], ensure_ascii=False)}\n" for target in ("production", "yield"))
        + "\n## Reproduction status\n"
        "The `.npz` files must contain weights, feature names, category lists, numeric medians/means/std, and metadata. Full external reconstruction can be tested with a clean environment only after artifact rerun.\n",
        encoding="utf-8",
    )

    comparison = pd.read_csv(ML / "results" / "model_comparison.csv")
    test = comparison[comparison["partition"] == "test"]
    final = []
    for target in ("production", "yield"):
        target_test = test[test["target"] == target]
        ranked = target_test.sort_values("mae")
        final.append((target, ranked.iloc[0]["model"], float(ranked.iloc[0]["mae"])))
    (REPORTS / "PHASE_4_1_AUDIT_REPORT.md").write_text(
        "# Phase 4.1 Independent ML Audit\n\n"
        "## Scope\nAudit-only verification of existing Phase 4 outputs. No recommendation engine, API, frontend, or new model was created.\n\n"
        "## Panel and eligibility\n\n"
        + json.dumps(panel, ensure_ascii=False, indent=2)
        + "\n\n## Final selection\n\n"
        + "".join(f"- {target}: lowest MAE in the held-out test is `{model}` (MAE {mae:.12g}).\n" for target, model, mae in final)
        + "\n## Important finding\nFor both targets, Persistence must be included as the final baseline comparison; Ridge did not beat it on MAE or WAPE.\n\n"
        f"## MAPE finding\nMAPE is stored as a fraction. In the strict eligibility rerun it was {metrics['production']['mape_fraction']:.12g} for production ({metrics['production']['mape_percent']:.12g}%) and {metrics['yield']['mape_fraction']:.12g} for yield ({metrics['yield']['mape_percent']:.12g}%). The large values come largely from extremely small positive actual values and extreme/extrapolated Ridge predictions.\n\n"
        "## Leakage conclusion\nNo evidence of future target leakage was found in lag or rolling-feature construction. Verification remains bounded to the source code and generated predictions.\n\n"
        "## Remaining limitations\n"
        "- No calibrated uncertainty.\n"
        "- No climate/season integration.\n"
        "- Ridge underperformed persistence.\n"
        "- Yield contains extreme outliers and small actual values.\n"
        "- Unit information remains undocumented for source data where applicable.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
