# Telecom Churn Intelligence Platform

An end-to-end machine learning pipeline for predicting customer churn in the telecommunications industry — covering everything from raw data ingestion through model training, with automated orchestration, versioning, and monitoring.

---

## What This Project Does

Customer churn is one of the costliest challenges for telecom companies. This platform automates the full lifecycle of a churn prediction system: it pulls data from multiple sources, validates and transforms it, manages features in a dedicated store, versions every dataset state with DVC, and trains classification models tracked via MLflow — all orchestrated through Apache Airflow.

---

## Dataset

**Source:** IBM Telco Customer Churn (via Kaggle + Hugging Face API)  
**Scale:** 7,043 customer records · 21 attributes · Binary churn target

| Category | Features |
|---|---|
| Demographics | gender, SeniorCitizen, Partner, Dependents |
| Services | PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies |
| Account | Contract, PaperlessBilling, PaymentMethod |
| Financial | MonthlyCharges, TotalCharges |
| Behavioral | tenure |

---

## Pipeline Architecture

```
Data Ingestion → Raw Storage → Validation → Preparation → Transformation → Feature Store → Versioning → Model Training
```

| Stage | Module | Output |
|---|---|---|
| Data Ingestion | `src/data_ingestion.py` | `data/raw/` |
| Raw Storage | `src/raw_data_storage.py` | Organized catalog |
| Validation | `src/data_validation.py` | `reports/validation/` |
| Preparation | `src/data_preparation.py` | `data/processed/` |
| Transformation | `src/data_transformation_storage.py` | `data/processed/training_sets/` |
| Feature Store | `src/feature_store.py` | `data/feature_store/` |
| Versioning | `src/data_versioning.py` | DVC `.dvc` snapshots |
| Model Training | `src/build_model.py` | `data/models/` |

---

## Project Structure

```
churn-intelligence-platform/
├── src/                            # Core pipeline modules
│   ├── data_ingestion.py           # CSV + Hugging Face API ingestion
│   ├── raw_data_storage.py         # Raw data cataloging
│   ├── data_validation.py          # Schema and quality checks
│   ├── data_preparation.py         # Cleaning, encoding, scaling
│   ├── data_transformation_storage.py  # Feature engineering
│   ├── feature_store.py            # Feature management layer
│   ├── data_versioning.py          # DVC-based versioning
│   ├── build_model.py              # Model training + MLflow logging
│   ├── airflow_docker/             # Airflow startup scripts
│   └── utils/
│       ├── __init__.py
│       └── logger.py               # Centralized logging
├── airflow/
│   ├── dags/
│   │   └── churn_prediction_pipeline.py
│   └── setup_airflow.py
├── config/
│   └── dvc/                        # DVC pipeline config
├── data/
│   ├── raw/                        # Ingested source files
│   ├── processed/                  # Cleaned and transformed data
│   ├── feature_store/              # Engineered features
│   ├── eda/                        # EDA plots (raw + cleaned)
│   └── models/                     # Trained model artifacts
├── database/
│   └── init.sql                    # Database schema
├── docs/                           # Technical documentation
├── logs/                           # Per-pipeline log files
├── main_pipeline.py                # Single-command pipeline runner
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

---

## Quick Start

### Option 1: Local (Recommended for Development)

```bash
git clone <repository-url>
cd churn-intelligence-platform

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt

cp .env.example .env
# Edit .env with your values

export PYTHONPATH=$PYTHONPATH:$(pwd)
python main_pipeline.py
```

### Option 2: Docker

```bash
cp .env.example .env
docker-compose up -d
```

### Option 3: Airflow Orchestration

```bash
python airflow/setup_airflow.py
airflow scheduler &
airflow webserver --port 8080
airflow dags trigger churn_prediction_pipeline
```

---

## Environment Configuration

```bash
# Required
export PYTHONPATH=$PYTHONPATH:$(pwd)
export LOG_LEVEL=INFO

# Optional — cloud storage for DVC remote
export AWS_ACCESS_KEY_ID=your-access-key
export AWS_SECRET_ACCESS_KEY=your-secret-key
export S3_BUCKET_NAME=your-bucket-name

# Optional — remote MLflow tracking
export MLFLOW_TRACKING_URI=http://localhost:5000
```

---

## Model Performance Targets

| Metric | Target |
|---|---|
| Accuracy | > 85% |
| Precision | > 80% |
| Recall | > 75% |
| F1-Score | > 0.80 |
| AUC-ROC | > 0.85 |

Supported model types: `random_forest`, `logistic_regression`

```bash
# Train a specific model type
python src/build_model.py --model_type random_forest

# Launch MLflow UI to review experiments
mlflow ui --backend-store-uri file:///tmp/mlflow-runs
```

---

## Data Versioning with DVC

Every pipeline stage creates a DVC snapshot — any data state is fully reproducible.

```bash
dvc init
dvc remote add -d myremote s3://your-bucket/dvc-store
dvc repro
dvc dag
```

---

## Troubleshooting

| Issue | Resolution |
|---|---|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` and set `PYTHONPATH` |
| `FileNotFoundError: data/raw` | Ensure data ingestion completed successfully |
| `Permission denied` | Run `chmod -R 755 data/ logs/` |
| Memory errors | Subsample with `head -1000` for local testing |
| MLflow UI not loading | Ensure `mlflow ui` is running on port 5000 |

Enable verbose logging: `export LOG_LEVEL=DEBUG`

---

## Tech Stack

| Layer | Tools |
|---|---|
| Data Processing | Pandas, NumPy, scikit-learn |
| Orchestration | Apache Airflow |
| Versioning | DVC |
| Experiment Tracking | MLflow |
| Containerization | Docker, Docker Compose |
| Storage | SQLite (local) / PostgreSQL (production) |
| Logging | Python logging (centralized via `utils/logger.py`) |

---

## Documentation

- `docs/01_Problem_Formulation.md` — Business framing and objectives
- `docs/02_Data_Ingestion.md` — Ingestion sources and retry logic
- `docs/06_Data_Transformation.md` — Feature engineering details
- `docs/08_Data_Versioning.md` — DVC workflow guide
- `docs/10_Airflow_Orchestration.md` — DAG setup and monitoring
- `docs/11_Docker_Setup.md` — Container configuration
- `docs/12_Cloud_Setup.md` — AWS/GCP deployment guide

---

## Author

**Varun**
