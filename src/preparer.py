from pathlib import Path

import pandas as pd

from src.pipeline import nettoyer

RACINE = Path(__file__).resolve().parent.parent
BRUT = RACINE / "data" / "raw" / "clients.csv"
PROPRE = RACINE / "data" / "clean" / "clients_propre.csv"


def main():
    df = pd.read_csv(BRUT)
    propre = nettoyer(df)
    PROPRE.parent.mkdir(parents=True, exist_ok=True)
    propre.to_csv(PROPRE, index=False)
    print(f"Prepare : {len(df)} lignes brutes -> {len(propre)} lignes propres")


if __name__ == "__main__":
    main()
