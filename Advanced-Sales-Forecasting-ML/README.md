# Advanced Sales Forecasting & Revenue Prediction

**Internship Project | Machine Learning | Python**

**Developed by:** S. BALA MURUGAN  
**Programme:** BCA Data Science  
**Institution:** SRM Institute of Science and Technology, Ramapuram  

---

## Project Overview

This project develops an end-to-end machine learning workflow to estimate sales revenue from transaction attributes such as product category, region, sales channel, customer segment, quantity, unit price, discount, marketing spend, and order date. It demonstrates the complete applied data-science lifecycle: data validation, feature engineering, chronological model evaluation, model comparison, interpretation, and deployment of a simple prediction interface.

> **Dataset transparency:** The included 3,000-row dataset is synthetically generated for academic and internship demonstration. It is not confidential company data and does not represent actual business performance. Results should not be presented as validated commercial forecasts.

## Business Problem

Sales teams need estimates of expected transaction revenue to support planning, promotion analysis, and resource allocation. This project explores whether transaction and calendar information can be used to estimate sales amount and compares several regression approaches on a held-out, later time period.

## Objectives

- Prepare and validate structured sales transaction data.
- Engineer date-based features from order timestamps.
- Train and compare multiple regression algorithms.
- Use a chronological holdout and time-series cross-validation to reduce temporal leakage.
- Evaluate predictions using MAE, RMSE, R², and MAPE.
- Interpret model behaviour using permutation feature importance and residual analysis.
- Save the selected model and provide CLI and Streamlit prediction interfaces.

## Technology Stack

| Area | Tools |
|---|---|
| Language | Python |
| Data handling | Pandas, NumPy |
| Machine learning | Scikit-learn |
| Visualization | Matplotlib |
| Model persistence | Joblib |
| Interactive interface | Streamlit |
| Testing | Pytest |

## Machine Learning Workflow

1. **Data validation:** check required fields, empty data, and invalid target values.
2. **Feature engineering:** derive year, month, quarter, weekday, weekend flag, and cyclical month features.
3. **Temporal split:** sort transactions by date and reserve the latest 20% for final testing.
4. **Preprocessing:** impute missing numeric/categorical values, scale numeric features, and one-hot encode categories inside a Scikit-learn pipeline.
5. **Model comparison:** evaluate Ridge Regression, Random Forest, Extra Trees, and Gradient Boosting.
6. **Validation:** use expanding-window `TimeSeriesSplit` cross-validation on the training period.
7. **Selection:** select the model with the lowest holdout RMSE.
8. **Interpretation:** generate permutation feature importance, actual-vs-predicted, residual, monthly revenue, and model comparison plots.
9. **Prediction:** persist the selected pipeline and expose it through a command-line tool and Streamlit app.

## Repository Structure

```text
Advanced-Sales-Forecasting-ML/
├── app.py
├── data/
│   └── sales_data.csv
├── outputs/
│   ├── figures/
│   ├── best_sales_model.joblib       # generated after training
│   ├── model_comparison.csv          # generated after training
│   ├── test_predictions.csv          # generated after training
│   ├── feature_importance.csv        # generated after training
│   └── training_summary.json         # generated after training
├── sales_forecasting/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── evaluation.py
│   ├── modeling.py
│   ├── pipeline.py
│   ├── pipeline_runner.py
│   ├── predict.py
│   └── visualization.py
├── tests/
│   └── test_project.py
├── .gitignore
├── README.md
└── requirements.txt
```

Each Python module has one responsibility. The training pipeline is not copied into separate scripts; data handling, model construction, metrics, plotting, and prediction are maintained in their own modules.

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/Advanced-Sales-Forecasting-ML.git
cd Advanced-Sales-Forecasting-ML
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that terminal, then activate again.

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Train and evaluate models

Run from the repository root: 

```bash
python -m sales_forecasting.pipeline_runner
```

The pipeline writes the selected model, comparison metrics, held-out predictions, feature importance, training summary, and report figures to `outputs/`.

### 5. Launch the interactive application

```bash
streamlit run app.py
```

Train the model before launching the app. The interface accepts a hypothetical transaction and displays its estimated sales revenue.

### 6. Run tests

```bash
pytest -q
```

## Command-Line Prediction Example

After training, run: 

```bash
python -m sales_forecasting.predict --date 2025-10-15 --product Electronics --region South --channel Online --segment Returning --quantity 3 --unit-price 12000 --discount 0.10 --marketing-spend 800
```

The command prints the model's estimated revenue for the supplied transaction.

## Evaluation Metrics

| Metric | Interpretation |
|---|---|
| MAE | Average absolute prediction error, in sales units |
| RMSE | Penalizes larger prediction errors more strongly |
| R² | Proportion of target variance explained by the model |
| MAPE | Mean absolute percentage error, reported as a percentage |

The actual measured scores are generated when the training pipeline runs and are saved in `outputs/model_comparison.csv`. No performance score is hard-coded in this README.


## Model Results (Reproducible Run)

The following results were produced by running the included training pipeline on the included synthetic dataset (3,000 records; latest 20% held out by date). Your results may vary slightly with dependency versions.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random Forest | 10,945.71 | 22,334.58 | 0.9805 |
| Extra Trees | 11,157.75 | 23,189.14 | 0.9790 |
| Gradient Boosting | 13,633.51 | 26,841.48 | 0.9718 |
| Ridge Regression | 50,708.87 | 77,988.84 | 0.7620 |

**Selected model in this run:** Random Forest (lowest holdout RMSE). These are demonstration results on synthetic data, not evidence of performance on a real company's sales.

## Visual Preview

**Monthly revenue trend**

![Monthly revenue trend](outputs/figures/monthly_revenue_trend.png)

**Model comparison**

![Model comparison](outputs/figures/model_comparison.png)

**Actual vs predicted**

![Actual versus predicted sales](outputs/figures/actual_vs_predicted.png)

**Feature importance**

![Feature importance](outputs/figures/feature_importance.png)

## Generated Visual Reports

After training, the following plots are created in `outputs/figures/`:

- `monthly_revenue_trend.png` — monthly revenue pattern in the dataset.
- `model_comparison.png` — holdout RMSE comparison across candidate models.
- `actual_vs_predicted.png` — agreement between actual and predicted test values.
- `residual_distribution.png` — distribution of prediction errors.
- `feature_importance.png` — top predictors based on permutation importance on held-out data.

## Important Methodology Notes

- The final test period is later in time than the training period; random splitting is intentionally avoided.
- Preprocessing is fitted within each model pipeline to reduce data leakage.
- The target (`sales_amount`) is excluded from predictor features.
- The model estimates transaction revenue; it is not a causal analysis and does not prove that changing a feature will change sales.
- The sample dataset is synthetic. For a real business deployment, replace it with authorized, quality-checked sales records and repeat validation across relevant time periods.

## Internship Learning Outcomes

This project demonstrates practical experience in Python programming, data preparation, feature engineering, regression modelling, temporal validation, model evaluation, data visualization, model persistence, modular project organization, testing, and basic ML application deployment.

## Future Enhancements

- Validate against an approved real-world retail dataset.
- Add SKU-level and store-level aggregation with leakage-safe lag features.
- Introduce prediction intervals and monitor model drift.
- Add experiment tracking and automated model retraining.
- Deploy the application with a documented API and CI workflow.

## Author

**S. BALA MURUGAN**  
BCA Data Science  
SRM Institute of Science and Technology, Ramapuram  

---

*Created as an academic/internship portfolio project to demonstrate an end-to-end machine learning workflow.*
