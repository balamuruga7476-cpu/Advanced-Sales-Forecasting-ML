import pandas as pd
from sales_forecasting.data import prepare_features
from sales_forecasting.evaluation import regression_metrics

def test_calendar_feature_engineering():
    frame = pd.DataFrame({
        "order_date": ["2025-01-04"], "product_category": ["Electronics"],
        "region": ["South"], "sales_channel": ["Online"],
        "customer_segment": ["Returning"], "quantity": [2],
        "unit_price": [100.0], "discount_pct": [0.1],
        "marketing_spend": [50.0], "sales_amount": [180.0],
    })
    X, y = prepare_features(frame)
    assert X.loc[0, "month"] == 1
    assert X.loc[0, "is_weekend"] == 1
    assert y.iloc[0] == 180.0

def test_metrics_are_returned():
    result = regression_metrics([100, 200, 300], [110, 190, 310])
    assert result["MAE"] > 0
    assert result["RMSE"] > 0
    assert "R2" in result
