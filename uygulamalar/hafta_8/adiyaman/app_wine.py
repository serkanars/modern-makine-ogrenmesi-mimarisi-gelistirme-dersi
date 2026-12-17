from fastapi import FastAPI
from pydantic import BaseModel, Field
from pathlib import Path
from joblib import load
import uvicorn

app = FastAPI(title = "Wine Model Test API")
file_path = Path(__file__).with_name("wine_test.joblib")
model = load(file_path)

class PredictModel(BaseModel):
    alcohol: float = Field(ge = 0, allow_inf_nan = False)
    color_intensity: float = Field(ge = 0, allow_inf_nan = False)
    
@app.get("/health")
def health():
    return {"status": "200"}

@app.post("/prediction")
def prediction(prediction: PredictModel):
    new_predict = [[prediction.alcohol, prediction.color_intensity]]
    prediction_result = model.predict(new_predict)[0]
    
    prediction_probability = model.predict_proba(new_predict)[0][-1]
    print("Model tahmini: ", prediction_result, "Tahmin olasılığı: ", prediction_probability)
    return {"predict_class": int(prediction_result), "predict_proba": float(prediction_probability)}

if __name__ == "__main__":
    uvicorn.run(app , port = 5001)