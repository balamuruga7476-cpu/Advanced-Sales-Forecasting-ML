from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

def create_report_figures(df, metrics, predictions, importance, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    monthly = df.assign(month=df["order_date"].dt.to_period("M").dt.to_timestamp()).groupby("month")["sales_amount"].sum()
    fig, ax = plt.subplots(figsize=(11, 5))
    monthly.plot(ax=ax, linewidth=2)
    ax.set(title="Monthly Revenue Trend", xlabel="Month", ylabel="Revenue")
    ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(output_dir / "monthly_revenue_trend.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    metrics.sort_values("RMSE").plot.bar(x="Model", y="RMSE", ax=ax, legend=False)
    ax.set(title="Model Comparison — RMSE (lower is better)", ylabel="RMSE", xlabel="")
    ax.tick_params(axis="x", rotation=15); fig.tight_layout(); fig.savefig(output_dir / "model_comparison.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(predictions["actual_sales"], predictions["predicted_sales"], alpha=.55, s=18)
    lo=min(predictions["actual_sales"].min(), predictions["predicted_sales"].min())
    hi=max(predictions["actual_sales"].max(), predictions["predicted_sales"].max())
    ax.plot([lo,hi],[lo,hi], linestyle="--")
    ax.set(title="Actual vs Predicted Sales", xlabel="Actual sales", ylabel="Predicted sales")
    ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(output_dir / "actual_vs_predicted.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(predictions["residual"], bins=35, edgecolor="white")
    ax.set(title="Prediction Error Distribution", xlabel="Residual (actual − predicted)", ylabel="Frequency")
    ax.grid(axis="y", alpha=.2); fig.tight_layout(); fig.savefig(output_dir / "residual_distribution.png", dpi=160); plt.close(fig)

    top = importance.head(15).sort_values("importance")
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top["feature"], top["importance"])
    ax.set(title="Top 15 Predictive Features", xlabel="Permutation importance (R² decrease)")
    fig.tight_layout(); fig.savefig(output_dir / "feature_importance.png", dpi=160); plt.close(fig)
