"""Chargement du CSV horaire de Capital Bikeshare."""
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

RACINE = Path(__file__).resolve().parent.parent
COLONNES_CATEGORIELLES = [
    "season", "yr", "mnth", "holiday", "weekday", "workingday", "weathersit",
]


def charger_dataset(chemin: str | Path | None = None) -> pd.DataFrame:
    """Charge le CSV avec des dates et des catégories codées en entiers."""
    if chemin is None:
        load_dotenv(RACINE / ".env")
        chemin = os.getenv("DATASET_PATH") or "data/hour.csv"

    donnees = pd.read_csv(RACINE / chemin)
    donnees["dteday"] = pd.to_datetime(donnees["dteday"], format="%Y-%m-%d")
    return donnees.astype(dict.fromkeys(COLONNES_CATEGORIELLES, "category"))


def resumer(donnees: pd.DataFrame, max_lignes: int = 10) -> str:
    """Décrit le dataset et ajoute, à la demande, un échantillon de 10 lignes au plus."""
    schema = []
    for colonne, dtype in donnees.dtypes.items():
        description = f"{colonne} ({dtype})"
        if isinstance(dtype, pd.CategoricalDtype):
            codes = ", ".join(str(code) for code in dtype.categories[:12])
            if len(dtype.categories) > 12:
                codes += ", …"
            description += f" [{codes}]"
        schema.append(description)

    sections = [
        f"{len(donnees)} lignes, {len(donnees.columns)} colonnes.",
        "Colonnes et types\n" + "\n".join(schema),
    ]

    mesures = donnees.select_dtypes(include="number").drop(columns=["instant", "hr"], errors="ignore")
    if len(mesures.columns):
        stats = mesures.agg(["min", "median", "mean", "max"]).T.round(3)
        stats = stats.rename(columns={"median": "médiane", "mean": "moyenne"})
        sections.append("Statistiques numériques\n" + stats.to_string())

    taille = min(max(max_lignes, 0), 10, len(donnees))
    if taille:
        extrait = donnees.sample(n=taille, random_state=42).to_csv(index=False).rstrip()
        sections.append(f"Échantillon ({taille} lignes)\n{extrait}")

    return "\n\n".join(sections)
