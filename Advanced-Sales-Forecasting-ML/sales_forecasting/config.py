from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "sales_data.csv"
OUTPUT_DIR = ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
MODEL_PATH = OUTPUT_DIR / "best_sales_model.joblib"
METRICS_PATH = OUTPUT_DIR / "model_comparison.csv"
PREDICTIONS_PATH = OUTPUT_DIR / "test_predictions.csv"
IMPORTANCE_PATH = OUTPUT_DIR / "feature_importance.csv"
TARGET = "sales_amount"
RANDOM_STATE = 42
TEST_SIZE = 0.20
