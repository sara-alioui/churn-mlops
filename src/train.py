"""TP5 - Entraînement avec suivi MLflow."""
import argparse
import subprocess
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT = Path(__file__).resolve().parents[1]
TRACKING_URI = f"sqlite:///{PROJECT / 'mlflow.db'}"
EXPERIENCE = "churn-telecom"
MODEL_NAME = "churn-model"

DATA_PATH = str(PROJECT / "data" / "clean" / "clients_propre.csv")
TARGET = "churn"
ID_COLUMNS = ["client_id"]
SEED = 42


def charger_donnees(data):
    """Lit le CSV et renvoie X (features) et y (0/1)."""
    df = pd.read_csv(data)
    df = df.drop(columns=[c for c in ID_COLUMNS if c in df.columns])
    y = df[TARGET].astype(int)
    X = df.drop(columns=[TARGET])
    return X, y


def construire_pipeline(X, model, C, n_estimators, max_depth):
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])

    if model == "logreg":
        clf = LogisticRegression(C=C, max_iter=1000)
    elif model == "rf":
        clf = RandomForestClassifier(
            n_estimators=n_estimators, max_depth=max_depth,
            random_state=SEED, n_jobs=1)
    else:
        raise ValueError(f"Modèle inconnu : {model}")
    return Pipeline([("prep", prep), ("clf", clf)])


def _git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT, text=True).strip()
    except Exception:
        return "inconnu"


def entrainer(data, model, C=1.0, n_estimators=200, max_depth=None):
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIENCE)

    X, y = charger_donnees(data)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    pipe = construire_pipeline(X, model, C, n_estimators, max_depth)

    nom_run = f"logreg-C{C}" if model == "logreg" else f"rf-{n_estimators}-d{max_depth}"
    with mlflow.start_run(run_name=nom_run) as run:
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        pred = pipe.predict(X_test)

        auc = roc_auc_score(y_test, proba)
        f1 = f1_score(y_test, pred)
        acc = accuracy_score(y_test, pred)

        mlflow.log_param("model", model)
        if model == "logreg":
            mlflow.log_param("C", C)
        else:
            mlflow.log_param("n_estimators", n_estimators)
            mlflow.log_param("max_depth", max_depth)
        mlflow.log_param("seed", SEED)
        mlflow.log_param("data", str(data))

        mlflow.log_metric("auc", auc)
        mlflow.log_metric("f1", f1)
        mlflow.log_metric("accuracy", acc)

        mlflow.set_tag("git_commit", _git_commit())

        signature = infer_signature(X_train, pipe.predict_proba(X_train)[:, 1])
        mlflow.sklearn.log_model(
            sk_model=pipe,
            name="model",
            signature=signature,
            input_example=X_train.head(5),
            registered_model_name=MODEL_NAME,
            serialization_format="cloudpickle",
        )

        print(f"[{nom_run}] AUC={auc:.4f}  F1={f1:.4f}  ACC={acc:.4f}")
        return {"run_id": run.info.run_id, "auc": float(auc),
                "f1": float(f1), "accuracy": float(acc)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=DATA_PATH)
    p.add_argument("--model", default="logreg", choices=["logreg", "rf"])
    p.add_argument("--C", type=float, default=1.0)
    p.add_argument("--n_estimators", type=int, default=200)
    p.add_argument("--max_depth", type=int, default=None)
    a = p.parse_args()
    entrainer(a.data, a.model, a.C, a.n_estimators, a.max_depth)
