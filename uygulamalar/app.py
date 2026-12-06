from fastapi import FastAPI
from contextlib import asynccontextmanager
import joblib
from run_wine_precdiction import load_model
from pydantic import BaseModel, ConfigDict, Field
from typing import Annotated

model = joblib.load("models/wine_randomforest.joblib")

app = FastAPI(title="Wine Sınıflandırma")

class WineSample(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    alcohol: Annotated[float, Field(ge=0)]
    malic_acid: Annotated[float, Field(ge=0)]
    color_intensity: Annotated[float, Field(ge=0)]
    proline: Annotated[float, Field(ge=0)]
    hue: Annotated[float, Field(ge=0)]
    flavanoids: Annotated[float, Field(ge=0)]

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model, app.state.model_uri = load_model()
    yield

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict_one(sample: WineSample)
