
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import logging
import time

# Logging configuration
logging.basicConfig(
    filename="api.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# Load trained model
model = joblib.load("customer_churn_model.pkl")

app = FastAPI(title="Customer Churn Prediction API")

# Monitoring statistics
stats = {
    "total_requests": 0,
    "successful_predictions": 0,
    "failed_predictions": 0,
    "total_response_time": 0.0
}


class CustomerData(BaseModel):
    features: dict[str, float]


@app.get("/")
def home():
    return {"message": "Customer Churn Prediction API is running"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.get("/metrics")
def metrics():
    total = stats["successful_predictions"]

    average_time = (
        stats["total_response_time"] / total
        if total > 0 else 0
    )

    return {
        "total_requests": stats["total_requests"],
        "successful_predictions": stats["successful_predictions"],
        "failed_predictions": stats["failed_predictions"],
        "average_response_time_seconds": round(average_time, 4)
    }


@app.post("/predict")
def predict(data: CustomerData):
    stats["total_requests"] += 1
    start_time = time.time()

    try:
        # Get original model feature order
        feature_names = list(model.feature_names_in_)

        # Check required features
        if set(data.features.keys()) != set(feature_names):
            raise ValueError(
                "Please provide all 35 required features with correct names"
            )

        input_data = pd.DataFrame(
            [[data.features[name] for name in feature_names]],
            columns=feature_names
        )

        prediction = int(model.predict(input_data)[0])
        probability = float(model.predict_proba(input_data)[0][1])

        response_time = round(time.time() - start_time, 4)

        stats["successful_predictions"] += 1
        stats["total_response_time"] += response_time

        logging.info(
            f"Prediction completed. Result: {prediction}, "
            f"Response time: {response_time} seconds"
        )

        return {
            "prediction": prediction,
            "result": "Churn" if prediction == 1 else "Stay",
            "churn_probability": round(probability, 4),
            "response_time_seconds": response_time
        }

    except Exception as e:
        stats["failed_predictions"] += 1

        logging.error(f"Prediction error: {str(e)}")

        raise HTTPException(status_code=400, detail=str(e))
