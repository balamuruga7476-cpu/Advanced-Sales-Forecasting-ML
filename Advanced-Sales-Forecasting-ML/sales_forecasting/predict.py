import argparse
import joblib
import pandas as pd
from .config import MODEL_PATH
from .data import prepare_features

def predict_sales(order_date, product_category, region, sales_channel, customer_segment,
                  quantity, unit_price, discount_pct, marketing_spend):
    """Predict revenue for one hypothetical sales transaction."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Trained model not found. Run `python -m sales_forecasting.pipeline_runner` first.")
    row = pd.DataFrame([{"order_date": pd.Timestamp(order_date), "product_category": product_category,
                         "region": region, "sales_channel": sales_channel,
                         "customer_segment": customer_segment, "quantity": quantity,
                         "unit_price": unit_price, "discount_pct": discount_pct,
                         "marketing_spend": marketing_spend, "sales_amount": 0.0}])
    X, _ = prepare_features(row)
    model = joblib.load(MODEL_PATH)
    return float(model.predict(X)[0])

def main():
    parser = argparse.ArgumentParser(description="Predict sales revenue for a transaction.")
    parser.add_argument("--date", required=True, help="YYYY-MM-DD")
    parser.add_argument("--product", required=True)
    parser.add_argument("--region", required=True)
    parser.add_argument("--channel", required=True)
    parser.add_argument("--segment", required=True)
    parser.add_argument("--quantity", type=int, required=True)
    parser.add_argument("--unit-price", type=float, required=True)
    parser.add_argument("--discount", type=float, default=0.0, help="Fraction from 0 to 0.40")
    parser.add_argument("--marketing-spend", type=float, default=0.0)
    args = parser.parse_args()
    value = predict_sales(args.date, args.product, args.region, args.channel, args.segment,
                          args.quantity, args.unit_price, args.discount, args.marketing_spend)
    print(f"Predicted sales revenue: {value:,.2f}")

if __name__ == "__main__":
    main()
