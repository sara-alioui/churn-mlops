import mlflow, mlflow.sklearn, pandas as pd
URI = "sqlite:////home/sara/churn-mlops/mlflow.db"
mlflow.set_tracking_uri(URI)
mlflow.set_registry_uri(URI)
modele = mlflow.sklearn.load_model("models:/churn-model@champion")
df = pd.read_csv("/home/sara/churn-mlops/data/clean/clients_propre.csv").head(3)
X = df.drop(columns=["client_id", "churn"])
df["proba_churn"] = modele.predict_proba(X)[:, 1].round(4)
print(df[["client_id", "churn", "proba_churn"]])
