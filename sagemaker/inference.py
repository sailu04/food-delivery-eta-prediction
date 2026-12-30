from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
import os


app = FastAPI(
    title="Swiggy ETA SageMaker Inference"
)


# SageMaker extracts model.tar.gz here
MODEL_DIR = "/opt/ml/model"


# Load model and preprocessing pipeline
model = joblib.load(
    os.path.join(
        MODEL_DIR,
        "xgboost_eta_model.joblib"
    )
)

preprocessor = joblib.load(
    os.path.join(
        MODEL_DIR,
        "eta_preprocessor.joblib"
    )
)


class DeliveryInput(BaseModel):

    Distance_km: float
    order_hour: float
    day_of_week: int
    month: int
    is_weekend: int
    is_peak_hour: int
    Delivery_person_Age: int
    Delivery_person_Ratings: float
    Vehicle_condition: int
    multiple_deliveries: int
    Weatherconditions: str
    Road_traffic_density: str
    Type_of_order: str
    Type_of_vehicle: str
    Festival: str
    City: str


@app.get("/ping")
def ping():

    return {
        "status": "healthy"
    }


@app.post("/invocations")
def invocations(data: DeliveryInput):

    # Convert request into DataFrame
    input_data = pd.DataFrame(
        [data.model_dump()]
    )

    # Apply training preprocessing
    processed_data = preprocessor.transform(
        input_data
    )

    # Make prediction
    prediction = model.predict(
        processed_data
    )[0]

    # Prevent negative ETA
    prediction = max(0, prediction)

    return {
        "predicted_delivery_time_minutes": round(
            float(prediction),
            2
        )
    }