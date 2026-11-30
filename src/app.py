"""TP6 - API FastAPI de prédiction du churn."""
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

PROJECT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT / "model" / "model.joblib"
MODEL_VERSION = os.getenv("MODEL_VERSION", "1")
SEUIL = 0.5

COLONNES = [
    "anciennete_mois",
    "contrat",
    "forfait",
    "region",
    "charges_mensuelles",
    "data_go_mois",
    "nb_appels_service_client",
]

modele = {"pipeline": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Charge le modèle une seule fois, au démarrage de l'API."""
    modele["pipeline"] = joblib.load(MODEL_PATH)
    yield
    modele["pipeline"] = None


app = FastAPI(
    title="Churn API",
    description="Prédit la probabilité de départ (churn) d'un client télécom.",
    version=MODEL_VERSION,
    lifespan=lifespan,
)


class ClientEntree(BaseModel):
    """Entrée validée : catégories autorisées et bornes numériques."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "anciennete_mois": 2,
                "contrat": "Mensuel",
                "forfait": "Prepaye",
                "region": "Nord",
                "charges_mensuelles": 120.5,
                "data_go_mois": 10.0,
                "nb_appels_service_client": 5,
            }
        },
    )

    anciennete_mois: int = Field(ge=0, le=120)
    contrat: Literal["Mensuel", "Annuel", "Biennal"]
    forfait: Literal["Prepaye", "Postpaye", "Pro"]
    region: Literal["Nord", "Centre", "Sud", "Oriental"]
    charges_mensuelles: float = Field(ge=0, le=2000)
    data_go_mois: float = Field(ge=0, le=500)
    nb_appels_service_client: int = Field(ge=0, le=50)


class Prediction(BaseModel):
    probabilite: float
    classe: int
    version_modele: str


@app.get("/health")
def health():
    return {"status": "ok", "modele_charge": modele["pipeline"] is not None}


@app.post("/predict", response_model=Prediction)
def predict(client: ClientEntree):
    pipeline = modele["pipeline"]
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé")

    X = pd.DataFrame([client.model_dump()])[COLONNES]
    proba = float(pipeline.predict_proba(X)[0, 1])
    return Prediction(
        probabilite=round(proba, 4),
        classe=int(proba >= SEUIL),
        version_modele=MODEL_VERSION,
    )
