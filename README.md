# Enterprise Retail Intelligence Platform

An end-to-end machine learning platform that combines personalized recommendations, demand forecasting, and ranking optimization to support product discovery in retail applications.

The project explores how user interaction data and product demand estimates can be combined to generate more relevant product recommendations.

## Overview

The platform combines three main components:

- **Personalized Recommendations:** Learns user-product preferences using interaction data.
- **Demand Forecasting:** Estimates future product demand.
- **Ranking Optimization:** Combines recommendation scores and demand estimates to determine product rankings.

The system also incorporates user feedback to support model training and ranking improvements.

## Features

### 1. Recommendation System

- Implements a Two-Tower Neural Network using PyTorch.
- Learns user and product representations.
- Estimates user-product affinity.
- Generates personalized product recommendations.

### 2. Demand Forecasting

- Predicts future product demand.
- Generates demand estimates for individual products.
- Provides demand-related features to the ranking engine.

### 3. Hybrid Ranking Engine

Combines recommendation scores and demand estimates to calculate a final ranking score.

```text
Final Score = w1 × affinity_score + w2 × forecast_norm
```

The ranking weights are optimized using historical data rather than relying entirely on manually assigned values.

### 4. Feedback Collection

Collects user interactions such as:

- Product views.
- Clicks.
- Purchases.

The collected feedback can be used for model training, ranking evaluation, and recommendation improvements.

### 5. Ranking Optimization

The project explores two approaches:

**Regression-based optimization**
- Learns ranking weights from available data.
- Optimizes the contribution of recommendation and demand signals.

**Bayesian Personalized Ranking (BPR)**
- Uses pairwise learning to optimize product ordering.
- Learns preferences between interacted and non-interacted products.

## System Architecture

```text
User Interactions
       |
       v
Feedback Collection
       |
       v
Feature Engineering
       |
       +-------------------+
       |                   |
       v                   v
Recommendation Model   Demand Forecasting
(Two-Tower Network)         |
       |                   |
       v                   |
Affinity Scores             |
       |                   |
       +---------+---------+
                 |
                 v
          Hybrid Ranking
                 |
                 v
       Ranking Optimization
                 |
                 v
       Product Recommendations
                 |
                 v
          User Feedback
```

## Project Structure

```text
enterprise-retail-ai/
│
├── app/
│   ├── api.py
│   ├── routes/
│   │   ├── recommend.py
│   │   └── feedback.py
│   ├── services/
│   │   ├── ranking.py
│   │   └── recommendation.py
│   └── utils/
│       └── loaders.py
│
├── ml/
│   ├── models/
│   │   ├── two_tower_model.py
│   │   └── checkpoints/
│   ├── pipelines/
│   │   ├── ranking_pipeline.py
│   │   ├── generate_recs.py
│   │   └── forecast_pipeline.py
│   ├── training/
│   │   ├── train_bpr.py
│   │   └── retrain_model.py
│   └── features/
│       └── feature_engineering.py
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── feedback/
│
├── experiments/
│   ├── metrics/
│   └── logs/
│
├── config/
│   └── ranking_weights.csv
│
├── frontend/
│   ├── src/
│   ├── public/
│   └── package.json
│
├── notebooks/
├── scripts/
│   ├── run_pipeline.py
│   └── generate_global_recs.py
│
├── requirements.txt
└── .gitignore
```

## Getting Started

### Backend Setup

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Start the API server:

```bash
uvicorn serving.api:app --reload
```

### Frontend Setup

Navigate to the frontend directory:

```bash
cd frontend
npm install
npm start
```

## API Endpoints

### Get Recommendations

```http
GET /recommend?user_id=123
```

Returns product recommendations for the specified user.

### Submit User Feedback

```http
POST /feedback
```

Records user interaction data for subsequent analysis and model training.

## Training and Pipelines

The project includes scripts for generating recommendations, evaluating feedback, optimizing ranking weights, and training the BPR model.

```bash
python scripts/generate_global_recs.py
python scripts/feedback_metrics.py
python scripts/ranking_optimization.py
python scripts/train_bpr.py
```

## Technology Stack

| Component | Technology |
|---|---|
| Deep Learning | PyTorch |
| Recommendation Model | Two-Tower Network |
| Ranking | Regression, BPR |
| Backend | Python, FastAPI |
| Frontend | React |
| Data Processing | Python |
| Model Training | PyTorch |

## Project Objective

The main objective is to explore how recommendation models, demand forecasting, and ranking optimization can work together in a retail application.

Rather than treating recommendations as a standalone prediction task, the project considers product demand and user interactions as additional signals for ranking and recommendation quality.
