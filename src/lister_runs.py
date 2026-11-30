from pathlib import Path

import mlflow
from mlflow import MlflowClient

PROJECT = Path(__file__).resolve().parents[1]
mlflow.set_tracking_uri(f"sqlite:///{PROJECT / 'mlflow.db'}")
client = MlflowClient()

exp = client.get_experiment_by_name("churn-telecom")
runs = client.search_runs([exp.experiment_id])
runs.sort(key=lambda r: r.data.metrics.get("auc", 0), reverse=True)

print("Nombre de runs :", len(runs))
for r in runs:
    params = r.data.params
    metrics = {k: round(v, 4) for k, v in r.data.metrics.items()}
    print(r.info.run_name, "|", params, "|", metrics)

print("Versions du registre churn-model :")
for v in client.search_model_versions("name='churn-model'"):
    print("version", v.version, "| alias", v.aliases, "| run", v.run_id[:8])
