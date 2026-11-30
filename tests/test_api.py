"""TP6 - Tests de l'API FastAPI."""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.app import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    # Le "with" déclenche le démarrage de l'API (chargement du modèle)
    with TestClient(app) as c:
        yield c


CLIENT_A_RISQUE = {
    "anciennete_mois": 2,
    "contrat": "Mensuel",
    "forfait": "Prepaye",
    "region": "Nord",
    "charges_mensuelles": 120.5,
    "data_go_mois": 10.0,
    "nb_appels_service_client": 5,
}


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "KO"  # TEST CASSÉ VOLONTAIREMENT


def test_probabilite_dans_0_1(client):
    r = client.post("/predict", json=CLIENT_A_RISQUE)
    assert r.status_code == 200
    corps = r.json()
    assert 0.0 <= corps["probabilite"] <= 1.0
    assert corps["classe"] in (0, 1)
    assert corps["version_modele"]


def test_client_recent_mensuel_5_appels_a_risque(client):
    r = client.post("/predict", json=CLIENT_A_RISQUE)
    assert r.status_code == 200
    assert r.json()["classe"] == 1


def test_contrat_inconnu_renvoie_422(client):
    mauvais = {**CLIENT_A_RISQUE, "contrat": "Inconnu"}
    r = client.post("/predict", json=mauvais)
    assert r.status_code == 422
