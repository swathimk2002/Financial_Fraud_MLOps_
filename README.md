# Financial Fraud Detection Using Data Engineering, AWS, Kafka and MLOps

<p align="center">
  <img src="images/architecture.png" alt="Financial Fraud Detection MLOps Architecture" width="100%">
</p>

## 1. Project Overview

An end-to-end financial fraud detection project that combines machine learning, data engineering, cloud storage, streaming, model management, API deployment and monitoring.

The objective is to build a reusable MLOps pipeline that can process financial transactions, detect potentially fraudulent activity, serve predictions and monitor the system.

## 2. Project Architecture

The project follows these major phases:

1. **Data Ingestion:** Load transaction data from CSV, JSON, JSONL, Parquet and Excel files.
2. **Data Engineering:** Validate data, handle invalid records and manage dataset versions using DVC.
3. **Feature Engineering:** Generate transaction features using pre-transaction information.
4. **Feature Store:** Use Feast to manage and retrieve transaction features.
5. **Model Training:** Train and automatically compare Logistic Regression, Random Forest and XGBoost.
6. **Model Evaluation:** Evaluate models using precision, recall, F1-score, Average Precision and ROC-AUC.
7. **Model Registry:** Track and manage the selected model using MLflow.
8. **Deployment:** Serve predictions through FastAPI and Docker.
9. **Monitoring:** Use Evidently for data drift, Prometheus for metrics and Grafana for dashboards.
10. **CI/CD Automation:** Use GitHub Actions for automated testing and Docker image publishing to GHCR.

## 3. Dataset

Dataset: PaySim Synthetic Financial Transactions.

- Original records: 6,362,620
- Working sample: 200,000
- Sampling random state: 42
- Target column: `isFraud`
- Fraudulent transactions: 268
- Legitimate transactions: 199,732
- Fraud percentage: 0.134%

The original class imbalance is preserved in the working sample.

## 4. Model Development and Results

Three machine learning algorithms were compared:

- Logistic Regression
- Random Forest
- XGBoost

XGBoost was selected as the champion model.

### Validation Results

| Metric | XGBoost |
|---|---:|
| Average Precision | 0.9204 |
| Precision | 0.9444 |
| Recall | 0.8500 |
| F1-score | 0.8947 |

The model selection artifact records a classification threshold of 0.6.

The model is registered in MLflow as:

`Financial_Fraud_Detection_Model`

The registered champion alias points to model version 1.

## 5. Technologies Used

- **Programming:** Python 3.11, Pandas, Scikit-learn, XGBoost
- **Data Engineering:** DVC
- **Cloud Storage:** AWS S3, Boto3
- **Streaming:** Apache Kafka
- **Database:** PostgreSQL
- **Feature Store:** Feast
- **Experiment Tracking and Registry:** MLflow
- **API:** FastAPI
- **Containerization:** Docker and Docker Compose
- **Monitoring:** Evidently, Prometheus and Grafana
- **Automation:** GitHub Actions
- **Testing:** Pytest

## 6. Project Structure

- `data/` - Raw, validated, processed and sample datasets
- `src/` - Application source code
- `scripts/` - Project execution scripts
- `configs/` - Configuration files
- `feature_store/` - Feast feature store configuration and data
- `artifacts/` - Model metadata and supporting artifacts
- `mlartifacts/` - MLflow model artifacts
- `reports/` - Evaluation graphs and monitoring reports
- `docs/` - Detailed project documentation
- `tests/` - Automated test cases
- `.github/workflows/` - CI/CD workflow definitions
- `docker/` - Kafka and PostgreSQL configurations

## 7. Environment Setup

The project was developed on Windows using Python 3.11.9.

Navigate to the project directory:

`cd D:\Financial_Fraud_MLOps`

Activate the virtual environment:

`.\.venv\Scripts\Activate.ps1`

Install dependencies:

`python -m pip install -r requirements.txt`

Configure environment variables using the appropriate `.env` files.

Do not commit AWS credentials, database passwords or other secrets to Git.

## 8. Docker Services

The project uses Docker containers connected through the shared Docker network:

`financial-fraud-network`

| Service | Local URL / Port |
|---|---|
| FastAPI | http://localhost:8000 |
| FastAPI Swagger UI | http://localhost:8000/docs |
| PostgreSQL | localhost:5433 |
| Kafka external listener | localhost:9093 |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 |
| MLflow | http://127.0.0.1:5000 (when tracking server is running) |

Compose configurations:

- `docker-compose.yml` - FastAPI application
- `docker/postgres/docker-compose.yml` - PostgreSQL
- `docker/kafka/docker-compose.yml` - Kafka

The external Docker network must exist, and the required services must be connected to it before starting the API.

Use the existing Compose configurations and environment files to start the services. Keep database credentials in environment variables.

## 9. API Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Check API and model health |
| `/predict` | POST | Predict transaction fraud |
| `/features/{transaction_id}` | GET | Retrieve transaction features from Feast |
| `/metrics` | GET | Expose Prometheus metrics |

Swagger documentation:

http://localhost:8000/docs

## 10. Monitoring

### Evidently
- Historical data drift analysis.
- HTML and JSON drift reports.
- Live drift monitoring worker.

Existing reports:

- `reports/monitoring/historical_data_drift.html`
- `reports/monitoring/historical_data_drift.json`

### Prometheus
Collects application metrics from the FastAPI metrics endpoint.

### Grafana
Provides dashboards for prediction requests, successful predictions, fraudulent predictions, prediction errors and average prediction latency.

## 11. CI/CD Automation

GitHub Actions uses two workflows:

- `ci.yml`: Installs dependencies and runs automated tests.
- `cd.yml`: Builds and publishes the Docker image after successful CI on the configured feature branch.

Published image:

`ghcr.io/swathimk2002/financial-fraud-mlops`

Image tags:

- `latest`
- Commit SHA

The CD workflow publishes the Docker image to GitHub Container Registry. It does not automatically deploy the application to a live server.

## 12. Automated Testing

Run the test suite:

`python -m pytest -v`

Latest local test results:

- Total tests: 74
- Passed: 74
- Failed: 0
- Warnings: 3
- Execution time: 9.05 seconds

The tests cover ingestion, validation, preprocessing, feature engineering, model selection, API functionality, database operations, S3 storage and streaming.

## 13. Detailed Documentation

The `docs/` directory contains detailed documentation:

- `system_architecture.md`
- `data_pipeline.md`
- `dataset_card.md`
- `aws_s3_storage.md`
- `feature_store.md`
- `model_development.md`
- `kafka_streaming.md`
- `postgresql_database.md`
- `mlflow_model_registry.md`
- `api_deployment.md`
- `monitoring.md`
- `ci_cd.md`
- `testing.md`
- `troubleshooting.md`
- `professor_demo.md`

## 14. Limitations

- PaySim is a synthetic financial transaction dataset.
- The project uses a reproducible 200,000-row working sample.
- Real-world banking performance has not been established.
- The current deployment is a local Docker-based demonstration.
- GHCR publishing is automated, but live-server deployment is not configured.

## 15. Project Objective

This project demonstrates how data engineering, machine learning and MLOps technologies can be integrated into a reusable financial fraud detection pipeline, from transaction ingestion to model prediction and monitoring.
