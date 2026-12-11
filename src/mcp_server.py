"""Serveur MCP du projet.

Le client le lance en stdio avec python src/mcp_server.py.
La sortie standard est réservée au protocole MCP.
"""
from functools import cache

from mcp.server.fastmcp import FastMCP
from pandas.api.types import is_numeric_dtype

from donnees import charger_dataset, resumer

mcp = FastMCP("analyste")
OPERATIONS = ("mean", "median", "sum", "min", "max", "count")
MAX_GROUPES = 30


@cache
def _dataset():
    return charger_dataset()


@mcp.tool()
def resumer_dataset(max_lignes: int = 10) -> str:
    """Décrit le CSV horaire de Capital Bikeshare avant un calcul ou un regroupement.

    Renvoie les dimensions, les noms et types des colonnes, leurs codes catégoriels
    et les statistiques des mesures numériques. max_lignes limite l'échantillon
    entre 0 et 10 lignes. Avec 0, seuls le schéma et les statistiques sont renvoyés.
    """
    try:
        donnees = _dataset()
    except (OSError, ValueError, KeyError) as erreur:
        return f"Impossible de charger le dataset ({type(erreur).__name__}). Vérifiez DATASET_PATH et le format du CSV."

    return resumer(donnees, max_lignes)


@mcp.tool()
def statistiques(colonne: str, operation: str = "mean", groupe_par: str | None = None) -> str:
    """Calcule une statistique sur une colonne du CSV horaire de Capital Bikeshare.

    Utiliser les noms du CSV, par exemple colonne="cnt" et groupe_par="workingday"
    pour les locations par heure observée selon le type de jour (1 ouvré, 0 non ouvré).
    Les opérations mean, median, sum, min et max s'appliquent aux colonnes numériques.
    count compte les valeurs renseignées et accepte aussi les colonnes catégorielles.
    Sans groupe_par, renvoie une valeur. Avec groupe_par, renvoie une valeur par
    groupe observé, dans la limite de 30 groupes.
    """
    if operation not in OPERATIONS:
        return f"Opération inconnue '{operation}'. Choix possibles : {', '.join(OPERATIONS)}."

    try:
        donnees = _dataset()
    except (OSError, ValueError, KeyError) as erreur:
        return f"Impossible de charger le dataset ({type(erreur).__name__}). Vérifiez DATASET_PATH et le format du CSV."

    if colonne not in donnees.columns:
        return f"Colonne inconnue '{colonne}'."
    if groupe_par is not None and groupe_par not in donnees.columns:
        return f"Colonne de regroupement inconnue '{groupe_par}'."

    valeurs = donnees[colonne]
    if operation != "count" and not is_numeric_dtype(valeurs):
        return f"L'opération '{operation}' exige une colonne numérique. La colonne '{colonne}' est de type {valeurs.dtype}."

    titre = f"{operation}({colonne})"
    if groupe_par is None:
        return f"{titre} = {valeurs.agg(operation)}"

    if donnees[groupe_par].nunique(dropna=False) > MAX_GROUPES:
        return f"Le regroupement par '{groupe_par}' dépasse la limite de {MAX_GROUPES} groupes."

    par_groupe = donnees.groupby(groupe_par, observed=True, dropna=False)[colonne].agg(operation)
    lignes = [f"{groupe} = {valeur}" for groupe, valeur in par_groupe.items()]
    return "\n".join([f"{titre} par {groupe_par}", *lignes])


@mcp.tool()
def chercher_documentation(requete: str, k: int = 4) -> list[dict]:
    """Recherche en français ou en anglais dans le corpus Capital Bikeshare.

    Utiliser cet outil pour définir une colonne ou répondre d'après les documents.
    k est borné entre 1 et 8. Chaque passage fournit le texte, la source, la page
    pour un PDF, une citation prête à reprendre et un score de proximité.
    Un nom de colonne trouvé dans le dictionnaire donne priorité à ses définitions.
    Une liste vide signifie qu'aucun passage n'a atteint le seuil de proximité.
    """
    from rag import chercher

    try:
        return chercher(requete, k)
    except (OSError, RuntimeError, ValueError) as erreur:
        return [{"erreur": str(erreur)}]


if __name__ == "__main__":
    mcp.run(transport="stdio")
