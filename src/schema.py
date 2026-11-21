import pandera.pandas as pa

CONTRATS = ["Mensuel", "Annuel", "Biennal"]
FORFAITS = ["Prepaye", "Postpaye", "Pro"]
REGIONS = ["Nord", "Centre", "Sud", "Oriental"]
COLONNES_NUM = ["charges_mensuelles", "data_go_mois"]

schema = pa.DataFrameSchema(
    {
        "client_id": pa.Column(str, unique=True, nullable=False),
        "anciennete_mois": pa.Column(int, pa.Check.ge(0), nullable=False),
        "contrat": pa.Column(str, pa.Check.isin(CONTRATS), nullable=False),
        "forfait": pa.Column(str, pa.Check.isin(FORFAITS), nullable=False),
        "region": pa.Column(str, pa.Check.isin(REGIONS), nullable=False),
        "charges_mensuelles": pa.Column(float, pa.Check.ge(0), nullable=False),
        "data_go_mois": pa.Column(float, pa.Check.ge(0), nullable=False),
        "nb_appels_service_client": pa.Column(int, pa.Check.ge(0), nullable=False),
        "churn": pa.Column(int, pa.Check.isin([0, 1]), nullable=False),
    },
    strict=True,
)
