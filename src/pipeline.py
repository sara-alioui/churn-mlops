import numpy as np
import pandas as pd
from src.schema import COLONNES_NUM


def nettoyer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates(subset="client_id", keep="first").copy()
    for c in COLONNES_NUM:
        df.loc[df[c] < 0, c] = np.nan          # négatifs -> manquants
        df[c] = df[c].fillna(df[c].median())   # imputation par la médiane
    return df.reset_index(drop=True)
