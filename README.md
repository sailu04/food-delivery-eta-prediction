# Food Delivery ETA Prediction

Predicts food delivery time in minutes from distance, traffic, weather, rider and order details. Includes a FastAPI service, a Streamlit app, and the container used to serve the model on AWS SageMaker.

## Results

Trained and tested on 45,593 cleaned orders. Lower MAE and RMSE are better.

| Model | MAE (minutes) | RMSE | R² |
|---|---|---|---|
| Baseline | 7.63 | 9.39 | 0.00 |
| Random Forest | 3.16 | 3.95 | 0.82 |
| **XGBoost** | **3.12** | **3.93** | **0.83** |

The full comparison is in `notebooks/02_model_training.ipynb`.

## How it works

```text
Streamlit app -> FastAPI /predict -> preprocessing -> XGBoost -> minutes
```

| Folder | What is in it |
|---|---|
| `src/` | Data cleaning, feature engineering and the FastAPI service |
| `notebooks/` | Data exploration, training and model comparison |
| `models/` | Saved preprocessor and XGBoost model |
| `sagemaker/` | Container files for AWS SageMaker |

## Run it locally

```
docker build -t eta-api .
docker run -p 8000:8000 eta-api
```

In a second terminal:

```
pip install streamlit requests
streamlit run app.py
```

## AWS SageMaker deployment

The model was deployed as a SageMaker serverless endpoint in `eu-north-1`, using the custom container in `sagemaker/`:

- `Dockerfile` and `serve` start the service on port 8080.
- `inference.py` loads the model from `/opt/ml/model` and answers SageMaker's `/ping` and `/invocations` requests.
- The model and preprocessor are packed together as `model.tar.gz`.
