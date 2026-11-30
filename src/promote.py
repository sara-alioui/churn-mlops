"""TP5 - Registre MLflow : alias champion et export du modèle."""
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient

PROJECT = Path(__file__).resolve().parents[1]
TRACKING_URI = f"sqlite:///{PROJECT / 'mlflow.db'}"
MODEL_NAME = "churn-model"
ALIAS = "champion"
EXPORT_PATH = PROJECT / "model" / "model.joblib"


def _client():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_registry_uri(TRACKING_URI)
    return MlflowClient()


def promouvoir_meilleur():
    """Donne l'alias champion à la version ayant la meilleure AUC."""
    client = _client()
    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    if not versions:
        raise RuntimeError(f"Aucune version pour {MODEL_NAME}")

    meilleure, meilleure_auc = None, -1.0
    for v in versions:
        run = client.get_run(v.run_id)
        auc = run.data.metrics.get("auc")
        if auc is not None and auc > meilleure_auc:
            meilleure, meilleure_auc = v, auc

    client.set_registered_model_alias(MODEL_NAME, ALIAS, meilleure.version)
    print(f"champion = version {meilleure.version} (AUC={meilleure_auc:.4f})")
    return {"version": int(meilleure.version), "auc": float(meilleure_auc)}


def exporter_champion():
    """Sauvegarde le modèle champion dans model/model.joblib."""
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_registry_uri(TRACKING_URI)
    modele = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{ALIAS}")
    EXPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(modele, EXPORT_PATH)
    print(f"Modèle exporté : {EXPORT_PATH}")
    return str(EXPORT_PATH)


if __name__ == "__main__":
    promouvoir_meilleur()
    exporter_champion()
