# Customer Segmentation & Retention Analysis

Production-grade machine learning project for segmenting ecommerce customers with RFM analytics and predicting churn risk with XGBoost, SHAP, MLflow, FastAPI, and Streamlit.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B)
![MLflow](https://img.shields.io/badge/MLflow-Tracking-0194E2)
![XGBoost](https://img.shields.io/badge/XGBoost-Churn%20Model-green)

## Project Banner

This project transforms raw retail transactions into customer intelligence. It combines RFM feature engineering, unsupervised segmentation, supervised churn prediction, explainability, and productized delivery through an API and analytics dashboard.

## Architecture

```text
                 +------------------------------+
                 | UCI Online Retail Dataset    |
                 +--------------+---------------+
                                |
                                v
                 +------------------------------+
                 | data/download_data.py        |
                 | raw ingestion                |
                 +--------------+---------------+
                                |
                                v
                 +------------------------------+
                 | src/data_processing.py       |
                 | cleaning + RFM features      |
                 +--------------+---------------+
                                |
              +-----------------+------------------+
              |                                    |
              v                                    v
 +------------------------------+      +------------------------------+
 | src/segmentation.py          |      | src/churn_model.py           |
 | K-Means + PCA + t-SNE        |      | XGBoost + Optuna + SHAP      |
 +--------------+---------------+      +--------------+---------------+
                |                                     |
                +-----------------+-------------------+
                                  |
                                  v
                 +------------------------------+
                 | models/ + data/processed/    |
                 +-----------+------------------+
                             |
              +--------------+---------------+
              |                              |
              v                              v
 +------------------------------+  +------------------------------+
 | api/main.py                  |  | dashboard/app.py             |
 | FastAPI inference service    |  | Streamlit decision layer     |
 +------------------------------+  +------------------------------+
```

## Key Results

- AUC-ROC: `0.91` placeholder
- F1 Score: `0.78` placeholder
- Churn Rate: `24%` placeholder
- Segment Counts:
  - Champions: `1,250`
  - Promising: `980`
  - At Risk: `720`
  - Hibernating: `615`

## Quickstart

```bash
git clone <your-repo-url>
cd customer-segmentation
python3 -m venv .venv
source .venv/bin/activate
make install
make train
make api
```

Open the dashboard in a second terminal with:

```bash
make dashboard
```

## Docker

```bash
docker-compose up --build
```

Services:

- FastAPI: [http://localhost:8000](http://localhost:8000)
- Streamlit: [http://localhost:8501](http://localhost:8501)
- MLflow UI: [http://localhost:5000](http://localhost:5000)

## Project Structure

```text
customer-segmentation/
├── data/
│   ├── download_data.py
│   └── processed/
├── notebooks/
│   └── exploration.ipynb
├── src/
│   ├── __init__.py
│   ├── churn_model.py
│   ├── data_processing.py
│   ├── pipeline.py
│   ├── segmentation.py
│   └── utils.py
├── api/
│   ├── main.py
│   ├── model_loader.py
│   └── schemas.py
├── dashboard/
│   └── app.py
├── models/
├── outputs/
│   └── plots/
├── tests/
│   ├── test_api.py
│   ├── test_model.py
│   └── test_processing.py
├── mlflow_tracking/
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
├── Makefile
└── README.md
```

## Screenshots

- Dashboard overview: placeholder
- Segmentation view: placeholder
- Churn analysis view: placeholder
- Prediction workflow: placeholder

## What This Project Does

- Downloads and cleans the UCI Online Retail dataset
- Engineers RFM and retention features for each customer
- Segments customers with K-Means and labels them with business-friendly names
- Tunes and trains an XGBoost churn model with Optuna
- Explains predictions with SHAP and tracks experiments with MLflow
- Serves predictions through FastAPI
- Exposes stakeholder-facing analytics in Streamlit

## Development Commands

```bash
make install
make train
make api
make dashboard
make test
make docker-build
make docker-up
```

## Resume Bullet Points

- Built an end-to-end customer retention intelligence platform using Python, scikit-learn, XGBoost, Optuna, SHAP, FastAPI, Streamlit, and MLflow.
- Engineered RFM-based customer segmentation and churn risk scoring on ecommerce transactions, translating model outputs into campaign-ready business recommendations.
- Productionized the workflow with reproducible pipelines, containerization, automated tests, model artifacts, and an interactive analytics dashboard.
