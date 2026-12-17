import torch
from pathlib import Path
import uvicorn
import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field


app = FastAPI()

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_registry_uri("sqlite:///mlflow.db")

# Modeli MLflow Registry üzerinden yükleme
model_name = "wine_test"
model_version = 1


model = mlflow.sklearn.load_model("models:/wine_test/1")

# FastAPI uygulaması
app = FastAPI(
    title="Wine Prediction API",
    version="1.0.0"
)

# Gelen isteğin veri yapısı
class PredictionRequest(BaseModel):
    features: dict[str, float]


# Ana sayfa
@app.get("/")
def home():
    return {
        "status": "running",
        "model_name": model_name,
        "model_version": model_version
    }
    
# Tahmin endpoint'i
@app.post("/predict")
def predict(request: PredictionRequest):

    input_data = pd.DataFrame([request.features])

    prediction = model.predict(input_data)

    return {
        "prediction": prediction.tolist()[0],
        "model_version": model_version
    }


# Modelin beklediği değişkenler
@app.get("/features")
def features():
    return {
        "features": model.feature_names_in_.tolist()
    }

if __name__ == "__main__":
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000,
        reload=False
    )
   