from pathlib import Path

import pandas as pd

from src.schema import COLONNES_NUM

RACINE = Path(__file__).resolve().parent.parent
df = pd.read_csv(RACINE / "data" / "raw" / "clients.csv")

print("Lignes :", len(df))
print("Taux de churn : {:.1%}".format(df["churn"].mean()))
print("Doublons sur client_id :", df["client_id"].duplicated().sum())
print("Valeurs manquantes par colonne :")
print(df.isna().sum())
for c in COLONNES_NUM:
    print("Valeurs negatives dans", c, ":", (df[c] < 0).sum())
