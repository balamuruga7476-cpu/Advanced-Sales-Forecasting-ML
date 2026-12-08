from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORICAL = ["product_category", "region", "sales_channel", "customer_segment"]
NUMERIC = ["quantity", "unit_price", "discount_pct", "marketing_spend",
            "year", "month", "quarter", "day_of_week", "is_weekend", "month_sin", "month_cos"]

def build_preprocessor():
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("numeric", numeric, NUMERIC),
                              ("categorical", categorical, CATEGORICAL)])

def candidate_models():
    return {
        "Ridge Regression": Ridge(alpha=2.0),
        "Random Forest": RandomForestRegressor(n_estimators=250, min_samples_leaf=2,
                                                max_features=0.9, n_jobs=-1, random_state=42),
        "Extra Trees": ExtraTreesRegressor(n_estimators=250, min_samples_leaf=2,
                                           max_features=0.9, n_jobs=-1, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=180, learning_rate=0.05,
                                                       max_depth=2, loss="huber", random_state=42),
    }

def build_pipeline(estimator):
    return Pipeline([("preprocessor", build_preprocessor()), ("model", estimator)])
