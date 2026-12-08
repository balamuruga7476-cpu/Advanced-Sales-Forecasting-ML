import json
import joblib
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from .config import DATA_PATH, FIGURE_DIR, IMPORTANCE_PATH, METRICS_PATH, MODEL_PATH, OUTPUT_DIR, PREDICTIONS_PATH, RANDOM_STATE, TEST_SIZE
from .data import load_data, prepare_features
from .evaluation import regression_metrics
from .modeling import build_pipeline, candidate_models
from .visualization import create_report_figures

def run_training(data_path=DATA_PATH):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data(data_path).sort_values("order_date").reset_index(drop=True)
    X, y = prepare_features(df)
    split = int(len(df) * (1 - TEST_SIZE))
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    records, fitted = [], {}
    cv = TimeSeriesSplit(n_splits=4)
    for name, estimator in candidate_models().items():
        model = build_pipeline(estimator)
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv,
                                    scoring="neg_mean_absolute_error", n_jobs=1)
        model.fit(X_train, y_train)
        predicted = model.predict(X_test)
        record = {"Model": name, **regression_metrics(y_test, predicted),
                  "CV_MAE_mean": -cv_scores.mean(), "CV_MAE_std": cv_scores.std()}
        records.append(record)
        fitted[name] = (model, predicted)

    metrics = pd.DataFrame(records).sort_values("RMSE").reset_index(drop=True)
    best_name = metrics.loc[0, "Model"]
    best_model, best_predictions = fitted[best_name]
    metrics.to_csv(METRICS_PATH, index=False)
    joblib.dump(best_model, MODEL_PATH)

    prediction_frame = df.iloc[split:][["order_date", "product_category", "region", "sales_channel"]].copy()
    prediction_frame["actual_sales"] = y_test.to_numpy()
    prediction_frame["predicted_sales"] = best_predictions
    prediction_frame["residual"] = prediction_frame["actual_sales"] - prediction_frame["predicted_sales"]
    prediction_frame.to_csv(PREDICTIONS_PATH, index=False)

    # Permutation importance is calculated on held-out data for model-agnostic interpretation.
    sample_n = min(500, len(X_test))
    importance_result = permutation_importance(best_model, X_test.iloc[:sample_n], y_test.iloc[:sample_n],
                                               n_repeats=5, random_state=RANDOM_STATE, scoring="r2", n_jobs=1)
    importance = pd.DataFrame({"feature": X_test.columns, "importance": importance_result.importances_mean})
    importance = importance.sort_values("importance", ascending=False)
    importance.to_csv(IMPORTANCE_PATH, index=False)

    create_report_figures(df, metrics, prediction_frame, importance, FIGURE_DIR)
    summary = {"best_model": best_name, "training_rows": len(X_train), "testing_rows": len(X_test),
               "metrics": metrics.iloc[0].to_dict(), "data_note": "Synthetic demonstration dataset; replace with approved real sales data for business deployment."}
    (OUTPUT_DIR / "training_summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print("Training completed.")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:,.4f}"))
    print(f"\nBest model: {best_name}")
    print(f"Saved model: {MODEL_PATH}")
    return summary
