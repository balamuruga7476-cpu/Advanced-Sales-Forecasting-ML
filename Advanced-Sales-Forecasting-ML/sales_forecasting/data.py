import numpy as np
import pandas as pd
from .config import DATA_PATH, TARGET

REQUIRED_COLUMNS = [
    "order_date", "product_category", "region", "sales_channel",
    "customer_segment", "quantity", "unit_price", "discount_pct",
    "marketing_spend", TARGET,
]

def load_data(path=DATA_PATH):
    """Load and validate the transaction-level sales dataset."""
    df = pd.read_csv(path, parse_dates=["order_date"])
    missing = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if df.empty:
        raise ValueError("The sales dataset is empty.")
    if (df[TARGET] < 0).any():
        raise ValueError("Sales target contains negative values.")
    return df

def prepare_features(df):
    """Create calendar predictors without using future target information."""
    data = df.copy()
    date = pd.to_datetime(data.pop("order_date"))
    data["year"] = date.dt.year
    data["month"] = date.dt.month
    data["quarter"] = date.dt.quarter
    data["day_of_week"] = date.dt.dayofweek
    data["is_weekend"] = (date.dt.dayofweek >= 5).astype(int)
    data["month_sin"] = np.sin(2 * np.pi * date.dt.month / 12)
    data["month_cos"] = np.cos(2 * np.pi * date.dt.month / 12)
    y = data.pop(TARGET)
    return data, y
