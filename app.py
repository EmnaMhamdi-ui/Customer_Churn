"""API REST FastAPI exposant la fonction predict()."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from model_pipeline import load_model, predict_model

MODEL_PATH = "classifier.joblib"

app = FastAPI(title="Customer Churn API")

# Chargement du modèle depuis le disque au démarrage
model = load_model(MODEL_PATH)


class Features(BaseModel):
    CreditScore: int
    Gender: int
    Age: int
    Tenure: int
    Balance: float
    NumOfProducts: int
    HasCrCard: int
    IsActiveMember: int
    EstimatedSalary: float


@app.get("/")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(features: Features):
    """
    Effectue une prédiction en fonction des caractéristiques fournies.

    Args: features (dict) : caractéristiques du client.
    Returns: dict : {"prediction": 0 ou 1}
    Raises: HTTPException si une erreur survient pendant la prédiction.
    """
    try:
        prediction = predict_model(model, features.model_dump())
        return {"prediction": prediction}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
