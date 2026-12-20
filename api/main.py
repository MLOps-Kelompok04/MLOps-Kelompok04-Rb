
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from api.schemas import RumahInput

app = FastAPI(
    title="API Prediksi Harga Rumah Jakarta",
    description="API untuk memprediksi harga rumah menggunakan model MLflow.",
    version="1.0.0",
)

MODEL_NAME = "harga-rumah"
MODEL_ALIAS = "champion"
MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://mlflow:5000",
)

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

model = None
model_version = None

LOG_PATH = Path("logs/predictions.jsonl")


def load_model():
    """Memuat model champion dari MLflow Registry."""
    global model, model_version

    try:
        client = MlflowClient()
        registered_model = client.get_model_version_by_alias(
            MODEL_NAME,
            MODEL_ALIAS,
        )

        model_uri = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"
        loaded_model = mlflow.pyfunc.load_model(model_uri)

        model = loaded_model
        model_version = registered_model.version

    except (
        MlflowException,
        OSError,
        ValueError,
        ImportError,
    ) as error:
        model = None
        model_version = None
        print(f"Gagal memuat model MLflow: {error}")


@app.on_event("startup")
def startup_event():
    load_model()


@app.get("/health")
def health():
    return {
        "status": "healthy" if model is not None else "model_not_loaded",
        "model_version": model_version,
    }


@app.post("/predict")
def predict(data: RumahInput):
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model belum tersedia. Pastikan model champion sudah terdaftar di MLflow.",
        )

    try:
        input_data = data.model_dump()
        input_df = pd.DataFrame([input_data])
        prediction = float(model.predict(input_df)[0])

        if prediction < 0:
            raise ValueError("Prediksi harga bernilai negatif.")

        response = {
            "prediksi_harga": prediction,
            "model_version": model_version,
        }

        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

        log_data = {
            "input": input_data,
            "output": response,
            "time": datetime.now(UTC).isoformat(),
            "model_version": model_version,
        }

        with LOG_PATH.open("a", encoding="utf-8") as file:
            file.write(json.dumps(log_data, ensure_ascii=False) + "\n")

        return response

    except HTTPException:
        raise
    except (ValueError, TypeError, OSError, MlflowException) as error:
        raise HTTPException(
            status_code=500,
            detail=f"Gagal melakukan prediksi: {error!s}",
        )
