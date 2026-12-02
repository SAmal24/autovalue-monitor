# AutoValue Monitor

### Automotive Resale Value Prediction & Model Monitoring

![Python](https://img.shields.io/badge/Python-3.12-3776AB)
![CatBoost](https://img.shields.io/badge/ML-CatBoost-FFCC00)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B)
![Docker](https://img.shields.io/badge/Docker-Enabled-2496ED)
![Tests](https://img.shields.io/badge/Local%20Tests-37%20Passed-success)
![Version](https://img.shields.io/badge/Version-1.0.0-blue)

An end-to-end Data Science and MLOps portfolio project
designed to predict automotive resale prices, monitor model
stability, detect statistical drift and investigate
prediction-related financial exposure.

---
![AutoValue Monitor Dashboard](docs/screenshots/overview.png)

---

## Project Overview

Machine learning models can lose predictive reliability
when input data, market conditions or target distributions
change over time.

AutoValue Monitor explores these challenges in the context
of automotive resale value prediction, with applications
to residual value risk monitoring and automotive financing.

The project combines predictive modelling, statistical
monitoring, data engineering, geographical analysis and
interactive decision-support dashboards.

## Key Results

| Indicator | Result |
|---|---:|
| Original vehicle transactions | 558,837 |
| Cleaned transactions | 558,799 |
| Training transactions | 357,181 |
| Validation transactions | 46,277 |
| Independent temporal test transactions | 155,134 |
| Models compared | 5 |
| Test R² | 92.21% |
| Test MAE | $1,598.55 |
| Validation MAE reduction vs median baseline | 80.41% |
| Monitoring records | 201,411 |
| Monitored input features | 15 |
| Injected drift scenarios detected | 4/4 |
| Automated local tests passed | 37/37 |

## Core Features

- Automated data cleaning and quality assessment
- Automotive feature engineering
- Chronological train, validation and test splitting
- Machine learning model benchmarking
- CatBoost regression
- Data drift detection using PSI and KS statistics
- Prediction and target drift monitoring
- Temporal performance and bias monitoring
- Business risk indicators and alerting
- Geographical performance decomposition
- Controlled synthetic drift simulations
- Interactive Streamlit dashboard
- Automated testing and Docker deployment

## Architecture

```mermaid
flowchart TD
    A[Raw Automotive Transactions] --> B[Data Quality and Cleaning]
    B --> C[Feature Engineering]
    C --> D[Temporal Data Split]
    D --> E[Model Benchmarking]
    E --> F[CatBoost Regression]
    F --> G[Prediction Pipeline]
    G --> H[Performance Monitoring]
    G --> I[Data Drift Detection]
    G --> J[Prediction and Target Drift]
    H --> K[Business Risk Analytics]
    I --> K
    J --> K
    K --> L[Geographical Investigation]
    K --> M[Alerting Engine]
    F --> N[Controlled Stress Testing]
    L --> O[Interactive Dashboard]
    M --> O
    N --> O
```

## Machine Learning Benchmark

Models are compared on the same chronological validation
dataset.

| Model | MAE (USD) | RMSE (USD) | R² |
|---|---:|---:|---:|
| Dummy Mean | 6,809.22 | 9,076.45 | -0.0011 |
| Dummy Median | 6,785.37 | 9,218.84 | -0.0328 |
| Linear Regression | 4,823.27 | 6,782.29 | 0.4410 |
| CatBoost Numerical | 4,347.76 | 6,391.72 | 0.5035 |
| CatBoost Full | 1,329.60 | 2,240.64 | 0.9390 |

CatBoost Full was selected as the reference model.
The external market valuation feature (MMR) and vehicle
identifiers (VIN) were excluded from model inputs.

The selected model achieved an R² of 0.9221 on the
subsequent temporal test dataset.

## Model Monitoring

The monitoring engine evaluates:

- Population Stability Index (PSI)
- Kolmogorov-Smirnov statistic
- Missing-value rates
- Previously unseen categories
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² and prediction bias
- Weighted Absolute Percentage Error (WAPE)

### Historical Monitoring Results

| Period | Transactions | MAE (USD) | MAE Change | Alert |
|---|---:|---:|---:|---|
| March 2015 | 46,277 | 1,329.60 | Reference | Reference |
| April 2015 | 1,450 | 3,098.22 | +133.02% | Critical |
| May 2015 | 52,444 | 1,574.32 | +18.41% | Warning |
| June 2015 | 99,938 | 1,582.51 | +19.02% | Warning |
| July 2015 | 1,302 | 2,135.67 | +60.63% | Critical |

April and July have relatively low transaction volumes.
Their representativeness requires additional investigation.

## Geographical Risk Investigation

The project includes a decomposition of changes in MAE
into three components:

- Geographical composition effect
- Within-group performance effect
- Changes in geographical support

In April 2015, the observed MAE increase was approximately
$1,768.62.

The within-group component accounted for approximately
96.85% of this increase, suggesting that geographical
composition alone did not explain the deterioration.

This decomposition is an accounting identity,
not a causal analysis.

## Controlled Drift Stress Testing

| Scenario | MAE Change | Detection |
|---|---:|---|
| Unmodified control | 0.00% | REVIEW |
| Mileage corruption | +205.11% | PASS |
| Missing manufacturer | +42.81% | PASS |
| Prediction shift | +120.39% | PASS |
| Target shift | +136.86% | PASS |

All four injected drift scenarios were detected.

The unmodified control triggered a warning on the vehicle
trim feature. This highlights the need for feature-specific
threshold calibration and further false-positive analysis.

These experiments are synthetic and do not establish
general production detection rates.

## Interactive Dashboard

AutoValue Monitor provides eight interactive analytical
workspaces designed for Data Science and Risk Management teams.

### Executive Overview

Monitor model health, key performance indicators,
monthly degradation and critical alerts.

![Executive Overview](docs/screenshots/overview.png)

### Model Performance

Compare machine learning models, evaluate temporal
performance and investigate manufacturer-level errors.

![Model Performance](docs/screenshots/performance.png)

### Data Drift Detection

Monitor 15 input features using Population Stability
Index and Kolmogorov-Smirnov statistics.

![Data Drift](docs/screenshots/data-drift.png)

### Prediction & Target Drift

Investigate changes in predicted and observed
automotive resale price distributions.

![Prediction Drift](docs/screenshots/prediction-drift.png)

### Business Risk Analytics

Analyse prediction bias, WAPE, gross overestimation,
underestimation and invalid predictions.

![Business Risk](docs/screenshots/business-risk.png)

### Geographical Impact Analysis

Explore spatial performance variations and decompose
model degradation into composition and within-group effects.

![Geographical Analysis](docs/screenshots/geographical.png)

### Controlled Stress Testing

Evaluate monitoring robustness through synthetic
drift scenarios and controlled experiments.

![Stress Testing](docs/screenshots/stress-testing.png)

### Model Information

Explore model architecture, feature importance,
methodology and technical limitations.

![Model Information](docs/screenshots/model-information.png)
## Technology Stack

| Domain | Technologies |
|---|---|
| Programming | Python |
| Data processing | Pandas, NumPy |
| Statistical analysis | SciPy |
| Machine learning | Scikit-learn, CatBoost |
| Data visualization | Plotly |
| Dashboard | Streamlit |
| Testing | Pytest, pytest-cov |
| Containerization | Docker, Docker Compose |
| Version control | Git, GitHub |

## Repository Structure

```text
autovalue-monitor/
├── .github/workflows/
├── .streamlit/
├── dashboard/
│   └── app.py
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── reports/
├── src/
│   ├── data_loader.py
│   ├── eda.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── baseline.py
│   ├── train.py
│   ├── evaluation.py
│   └── monitoring/
│       ├── data_drift.py
│       ├── performance.py
│       └── stress_tests.py
├── tests/
├── Dockerfile
├── compose.yaml
├── requirements.txt
├── requirements-dashboard.txt
└── README.md
```

## Getting Started

### 1. Python environment

Python 3.12 is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Dataset

Download the Vehicle Sales and Market Trends dataset:

https://www.kaggle.com/datasets/syedanwarafridi/vehicle-sales-data

Place the extracted file at:

```text
data/raw/car_prices.csv
```

The original dataset is not redistributed in this repository.

### 3. Reproduce the analytical pipeline

```bash
python src/data_loader.py
python src/eda.py
python src/preprocessing.py
python src/feature_engineering.py
python src/baseline.py
python src/train.py
python src/evaluation.py
python src/monitoring/data_drift.py
python src/monitoring/performance.py
PYTHONPATH="$PWD/src" python src/monitoring/stress_tests.py
```

### 4. Launch the dashboard

```bash
python -m streamlit run dashboard/app.py
```

Open `http://localhost:8501`.

### 5. Run with Docker

Generate the analytical reports and monitoring dataset
before starting the container.

```bash
docker compose up -d --build
```

```bash
docker compose ps
```

Open `http://localhost:8501`.

The Docker image contains the dashboard runtime.
Training and report generation are performed separately.

To stop the application:

```bash
docker compose down
```

## Testing

```bash
python -m pytest tests/ -v
```

Generate the coverage report:

```bash
python -m pytest tests/ --cov=src --cov-report=html
```

The initial local test suite contains 37 passing cases,
with approximately 24% source-code coverage.

Report-dependent tests are skipped when the generated
reports are not available.

## Methodological Limitations

- Historical automotive auction data from 2014–2015.
- Resale price prediction rather than contractual
  three-year residual value forecasting.
- Exploratory PSI and alert thresholds.
- Limited representativeness of some monitoring periods.
- March validation also used for model selection.
- Non-positive raw predictions require business rules.
- Prediction gaps are not actual financial losses.
- Additional calibration and test coverage are required
  before production use.

## Roadmap

- Feature-specific drift threshold calibration
- Expanded integration and dashboard testing
- Automated monitoring report generation
- Prediction validation and business-rule enforcement
- Model versioning and experiment tracking

## Author

**Sohaib Amal**

Final-year engineering student at Géodata Paris
(formerly ENSG), specializing in Information Systems
Technologies.

Interests: Data Science, Data Engineering, Machine Learning,
MLOps and Geospatial Analytics.

[LinkedIn](https://www.linkedin.com/in/sohaib-amal/)

---

Independent educational and professional portfolio project.
Not affiliated with an automotive manufacturer or
financial institution.

[![CI](https://github.com/SAmal24/autovalue-monitor/actions/workflows/ci.yml/badge.svg)](https://github.com/SAmal24/autovalue-monitor/actions/workflows/ci.yml)