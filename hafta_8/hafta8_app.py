from pathlib import Path

from fastapi import FastAPI
from joblib import load
from pydantic import BaseModel, Field

app = FastAPI()
dosya = Path(__file__).with_name("hafta8_wine.joblib")
model = load(dosya)


class Numune(BaseModel):
    alcohol: float = Field(ge=0, allow_inf_nan=False)
    color_intensity: float = Field(ge=0, allow_inf_nan=False)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(numune: Numune):
    girdi = [[numune.alcohol, numune.color_intensity]]
    tahmin = model.predict(girdi)[0]
    return {"sinif": int(tahmin)}
