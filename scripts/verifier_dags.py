"""Vérifie que tous les DAGs du dossier dags/ se chargent sans erreur."""
import os
import sys
from pathlib import Path

# Pas de DAGs d'exemple Airflow (doit être défini avant l'import d'Airflow)
os.environ.setdefault("AIRFLOW__CORE__LOAD_EXAMPLES", "false")

try:
    from airflow.dag_processing.dagbag import DagBag
except ImportError:
    from airflow.models import DagBag

DOSSIER = Path(__file__).resolve().parents[1] / "dags"
ATTENDUS = {"dataops_preparation", "mlops_entrainement"}

bag = DagBag(dag_folder=str(DOSSIER))

if bag.import_errors:
    for fichier, erreur in bag.import_errors.items():
        print(f"ERREUR d'import dans {fichier} :\n{erreur}")
    sys.exit(1)

ids = set(bag.dag_ids)
print("DAGs chargés :", sorted(ids))

manquants = ATTENDUS - ids
if manquants:
    print("DAGs manquants :", sorted(manquants))
    sys.exit(1)

print(f"OK : {len(ids)} DAG(s) chargé(s) sans erreur")
