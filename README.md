# salary-predictor

ML salary prediction with SHAP explainability and a FastAPI serving endpoint.

## Problem

Salary negotiation is asymmetric. Employers have market data; candidates have anecdotes. Public salary surveys are broad and lagging. A model that predicts salary from observable features (experience, education, role, location) and explains why a specific prediction was made gives candidates a data point they did not have before.

This project builds that pipeline end-to-end: data cleaning, feature engineering, XGBoost training, SHAP explainability, and a production-style FastAPI endpoint.

## Architecture

(TBD after model training)

## Trade-offs and Limitations

(TBD after evaluation)

## Quick Start

    git clone https://github.com/earljohn-spec/salary-predictor.git
    cd salary-predictor
    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    python src/train.py
    uvicorn src.api:app --reload

## Layout

    data/raw/          # Training dataset (Kaggle, mohithsairamreddy/salary-data)
    models/            # Serialized model artifacts (.ubj + ColumnTransformer)
    src/
      train.py         # Training pipeline
      inference.py     # Prediction and SHAP module
      api.py           # FastAPI application
    tests/             # pytest test suite
    plots/             # Generated SHAP visualizations
    requirements.txt   # Pinned dependencies

## Development

    pytest                     # Run full test suite
    uvicorn src.api:app        # Start API server

## Dataset

Source: https://www.kaggle.com/datasets/mohithsairamreddy/salary-data
Rows: 6,704
License: CC0 (public domain)