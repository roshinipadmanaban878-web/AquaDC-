# AquaDC — AI-Powered Data Center Water Intelligence

AquaDC is an end-to-end data science and machine learning project for monitoring, forecasting, detecting, explaining, and recommending actions for data-center water usage.

> Important: the initial dataset is synthetic and intended to model realistic operational patterns, seasonal effects, abnormal events, and cooling-water relationships for a data-center environment.

## Project goals

- Generate realistic hourly data for a 6–12 month window
- Store the time series in SQLite
- Clean, validate, and profile the dataset
- Build ML models to forecast water consumption
- Detect anomalous water usage with Isolation Forest
- Explain root causes using SHAP and feature importance
- Produce rule-based operational recommendations
- Expose results through a FastAPI backend
- Show live metrics and forecasts in a React dashboard

## Folder structure

```text
AquaDC/
├── api/
│   └── main.py
├── dashboard/
│   ├── index.html
│   ├── package.json
│   ├── src/
│   └── vite.config.js
├── data/
│   └── water_usage_hourly.csv
├── database/
│   └── aquadc.db
├── models/
│   └── best_water_model.joblib
├── reports/
│   └── generated charts
├── src/
│   ├── config.py
│   ├── data_pipeline.py
│   ├── database.py
│   ├── eda.py
│   ├── ml_pipeline.py
│   ├── recommendations.py
│   └── __init__.py
├── tests/
│   └── test_pipeline.py
├── aqua.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Quick start

1. Create a Python environment and install dependencies:

```bash
python -m pip install -r requirements.txt
```

2. Generate the dataset and train the model:

```bash
python aqua.py
```

3. Start the API:

```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
```

4. Start the dashboard:

```bash
cd dashboard
npm install
npm run dev
```

## Synthetic data notes

The generated dataset includes hourly timestamped measurements for:

- server workload
- ambient temperature
- humidity
- cooling load
- water flow
- tank level
- reused water volume
- total water consumption

The pipeline deliberately adds daily, weekly, and seasonal patterns, as well as abnormal operating windows to simulate realistic data-center conditions.

## ML pipeline

The forecasting workflow uses chronological splitting and compares:

- Linear Regression
- Random Forest Regressor
- XGBoost Regressor

It reports MAE, RMSE, R², and MAPE and saves the best model to `models/best_water_model.joblib`.

## API endpoints

- `/api/current`
- `/api/history`
- `/api/forecast`
- `/api/anomalies`
- `/api/recommendations`

## Dashboard

The React dashboard renders:

- current water use
- daily usage
- tank level
- reused water
- cooling demand
- 24-hour forecast
- anomaly alerts
- recommendations
- historical operations table

## Testing

```bash
python -m pytest -q
```

## License

Educational and research use.
