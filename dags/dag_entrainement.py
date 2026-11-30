"""TP5 - DAG mlops_entrainement : 4 entraînements en parallèle, puis champion."""
import sys
from datetime import datetime
from pathlib import Path

from airflow.sdk import dag, task

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

DATA_PATH = PROJECT / "data" / "clean" / "clients_propre.csv"
SEUIL_AUC = 0.75

CONFIGS = [
    {"model": "logreg", "C": 0.1},
    {"model": "logreg", "C": 1.0},
    {"model": "rf", "n_estimators": 200, "max_depth": 6},
    {"model": "rf", "n_estimators": 300, "max_depth": None},
]


@dag(
    dag_id="mlops_entrainement",
    schedule=None,
    start_date=datetime(2026, 1, 1),
    catchup=False,
    tags=["tp5", "mlflow"],
)
def mlops_entrainement():

    @task
    def verifier_donnees():
        import pandas as pd
        if not DATA_PATH.exists():
            raise FileNotFoundError(f"Données absentes : {DATA_PATH}")
        df = pd.read_csv(DATA_PATH)
        if "churn" not in df.columns or df.empty:
            raise ValueError("Fichier vide ou colonne churn manquante")
        return len(df)

    @task(max_active_tis_per_dag=2)
    def entrainer_modele(config: dict):
        from src.train import entrainer
        return entrainer(
            str(DATA_PATH),
            config["model"],
            C=config.get("C", 1.0),
            n_estimators=config.get("n_estimators", 200),
            max_depth=config.get("max_depth"),
        )

    @task
    def porte_qualite(resultats):
        meilleure = max(r["auc"] for r in resultats)
        print(f"Meilleure AUC = {meilleure:.4f} (seuil {SEUIL_AUC})")
        if meilleure < SEUIL_AUC:
            raise ValueError(f"AUC {meilleure:.4f} < {SEUIL_AUC} : promotion refusée")
        return meilleure

    @task
    def promouvoir():
        from src.promote import promouvoir_meilleur
        return promouvoir_meilleur()

    @task
    def exporter():
        from src.promote import exporter_champion
        return exporter_champion()

    runs = entrainer_modele.expand(config=CONFIGS)
    verifier_donnees() >> runs
    porte_qualite(runs) >> promouvoir() >> exporter()


mlops_entrainement()
