import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel

model = joblib.load("model.joblib")

app = FastAPI(title="Machine Failure Prediction API")

class MachineInput(BaseModel):
    air_temp_k: float
    process_temp_k: float
    rotational_speed_rpm: float
    torque_nm: float
    tool_wear_min: float

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(data: MachineInput):
    input_data = pd.DataFrame([data.model_dump()])
    prediction = int(model.predict(input_data)[0])
    probability = float(model.predict_proba(input_data)[0][1])

    return {
        "prediction": prediction,
        "failure_probability": probability
    }
