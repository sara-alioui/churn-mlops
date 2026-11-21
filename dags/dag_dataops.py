from datetime import datetime, timedelta
from pathlib import Path
import sys

from airflow.sdk import dag, task

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))  # pour importer src.schema et src.pipeline

BRUT = RACINE / "data" / "raw" / "clients.csv"
PROPRE = RACINE / "data" / "clean" / "clients_propre.csv"


@dag(
    dag_id="dataops_preparation",
    schedule="@daily",
    start_date=datetime(2026, 11, 1),
    catchup=False,
    default_args={"retries": 2, "retry_delay": timedelta(seconds=10)},
    tags=["dataops"],
)
def dataops_preparation():

    @task
    def extraire() -> str:
        if not BRUT.exists():
            raise FileNotFoundError(BRUT)
        return str(BRUT)

    @task
    def nettoyer_donnees(chemin_brut: str) -> str:
        import pandas as pd
        from src.pipeline import nettoyer

        df = nettoyer(pd.read_csv(chemin_brut))
        PROPRE.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(PROPRE, index=False)
        return str(PROPRE)

    @task
    def valider_donnees(chemin_propre: str) -> str:
        import pandas as pd
        from src.schema import schema

        schema.validate(pd.read_csv(chemin_propre), lazy=True)
        return chemin_propre

    @task
    def publier(chemin_valide: str) -> None:
        print(f"Lot valide et publie : {chemin_valide}")

    publier(valider_donnees(nettoyer_donnees(extraire())))


dataops_preparation()
