import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def regression_metrics(actual, predicted):
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)
    nonzero = np.abs(actual) > 1e-9
    mape = (np.abs((actual[nonzero] - predicted[nonzero]) / actual[nonzero]).mean() * 100) if nonzero.any() else np.nan
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted),
        "MAPE_percent": mape,
    }
