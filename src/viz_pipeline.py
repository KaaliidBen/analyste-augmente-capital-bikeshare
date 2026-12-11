"""Prépare, exécute et exporte des visualisations Plotly."""
import ast
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from html import escape
from pathlib import Path
from typing import Literal

import pandas as pd
import plotly.express as px
from plotly.graph_objects import Figure
from pydantic import BaseModel, Field

if __package__:
    from .donnees import resumer
    from .llm import get_llm
    from .sortie import structurer
else:
    from donnees import resumer
    from llm import get_llm
    from sortie import structurer

TypeGraphique = Literal["bar", "line", "scatter", "histogram", "box", "pie"]
TYPES = {"bar", "line", "scatter", "histogram", "box", "pie"}
PARAMETRES = {"x", "y", "color", "names", "values", "title", "labels", "nbins", "barmode"}


class Graphique(BaseModel):
    type: TypeGraphique
    x: str
    y: str | None = None
    couleur: str | None = None
    titre: str
    justification: str
    aggregation: Literal["aucune", "mean", "sum", "count", "median", "min", "max"] = "aucune"
    ordre: Literal["naturel", "croissant", "decroissant"] = "naturel"


class Recommandation(BaseModel):
    raisonnement: str = Field(description="Justification concise des mesures et des graphiques retenus")
    graphiques: list[Graphique] = Field(min_length=1, max_length=3)


@dataclass
class ResultatVisualisation:
    figures: list[Figure] = field(default_factory=list)
    journal: list[str] = field(default_factory=list)
    code: str = ""
    recommandation: Recommandation | None = None


def recommander(llm, resume: str, demande: str) -> Recommandation:
    """Choisit des graphiques et indique quelles données préparer pour chacun."""
    consigne = f"""Tu conçois des graphiques pour le CSV horaire de Capital Bikeshare.
Question de l'utilisateur :
{demande}

Résumé des données :
{resume}

Propose un à trois graphiques. Pour un dashboard, propose deux ou trois graphiques complémentaires.
Réutilise les noms exacts des colonnes. Pour la moyenne de locations par heure, utilise y="cnt" et aggregation="mean".
Les colonnes workingday et weathersit sont des catégories. hr est l'heure de 0 à 23.
Une courbe est de type line et un diagramme en barres de type bar.
Pour un profil par heure et par type de jour, utilise x="hr" et couleur="workingday".
Les types admis sont bar, line, scatter, histogram, box et pie.
aggregation vaut aucune, mean, sum, count, median, min ou max. Pour histogram et box, utilise aucune.
ordre vaut naturel, croissant ou decroissant selon la demande, le tri porte sur la mesure y.
Utilise null en l'absence de y ou de couleur. Une agrégation exige y.
Pour chaque graphique, donne un titre français précis et une justification courte.
Voici un exemple de structure. Choisis le type et les colonnes d’après la question :
{{"type":"bar","x":"hr","y":"cnt","couleur":null,"titre":"Locations par heure","justification":"Comparer les heures.","aggregation":"sum","ordre":"naturel"}}"""
    return structurer(llm, Recommandation, consigne)


def _preparer_table(df: pd.DataFrame, graphique: Graphique) -> pd.DataFrame:
    groupes = list(dict.fromkeys(c for c in (graphique.x, graphique.couleur) if c))
    colonnes = list(dict.fromkeys(groupes + ([graphique.y] if graphique.y else [])))
    absentes = [colonne for colonne in colonnes if colonne not in df]
    if absentes:
        raise ValueError(f"Colonnes absentes du CSV : {', '.join(absentes)}.")

    if graphique.aggregation == "aucune":
        table = df[colonnes].copy()
    else:
        if graphique.y is None or graphique.y in groupes:
            raise ValueError("L'agrégation exige une mesure y distincte des colonnes de regroupement.")
        table = (
            df.groupby(groupes, observed=True, dropna=False)[graphique.y]
            .agg(graphique.aggregation).reset_index()
        )

    if graphique.ordre != "naturel" and graphique.y:
        table = table.sort_values(graphique.y, ascending=graphique.ordre == "croissant")
        if graphique.type == "bar":
            table[graphique.x] = table[graphique.x].astype(str)
    elif graphique.type == "line":
        table = table.sort_values(graphique.x)
    return table


def code_du_plan(reco: Recommandation) -> str:
    appels = []
    for indice, graphique in enumerate(reco.graphiques):
        axes = (
            {"names": graphique.x, "values": graphique.y} if graphique.type == "pie"
            else {"x": graphique.x, "y": graphique.y, "color": graphique.couleur}
        )
        parametres = {**axes, "title": graphique.titre}
        libelles = {"hr": "Heure", "workingday": "Type de jour", "weathersit": "Classe météo"}
        if graphique.y == "cnt" and graphique.aggregation == "mean":
            libelles["cnt"] = "Locations moyennes par heure observée"
        parametres["labels"] = {colonne: libelles[colonne] for colonne in axes.values() if colonne in libelles}
        options = ", ".join(f"{cle}={valeur!r}" for cle, valeur in parametres.items() if valeur is not None)
        appels.append(f"px.{graphique.type}(tables[{indice}], {options})")
    return "figures = [\n    " + ",\n    ".join(appels) + "\n]"


def generer_code(
    llm,
    resume: str,
    reco: Recommandation,
    erreur: str | None = None,
    code_precedent: str | None = None,
) -> str:
    """Génère les appels Plotly, avec le dernier échec lors d'une réparation."""
    forme = code_du_plan(reco)
    consigne = f"""Réponds uniquement par une affectation Python à figures.
Voici la forme attendue, avec le type, les tables et les paramètres du plan à respecter :
{forme}

Conserve le type, les axes, l'indice de la table et le titre de chaque appel.
Tu peux compléter labels pour rendre les unités lisibles.
Réponds avec la seule affectation, éventuellement dans un bloc python.

Résumé sans lignes brutes :
{resume}

Recommandation validée :
{reco.model_dump_json(exclude_none=True)}
"""
    if erreur:
        consigne += f"\nCorrige cette erreur : {erreur}\nCode précédent :\n{code_precedent}"
    return llm.invoke(consigne).text


def extraire_code(texte: str) -> str:
    """Accepte un bloc de code unique ou une réponse contenant le code brut."""
    blocs = re.findall(r"```(?:python|py)?\s*\n(.*?)```", texte, flags=re.DOTALL | re.IGNORECASE)
    if len(blocs) > 1:
        raise ValueError("La réponse doit contenir un seul bloc Python.")
    code = (blocs[0] if blocs else texte).strip()
    code = re.sub(r"(?m)^[ \t]*import plotly\.express as px[ \t]*\r?\n?", "", code)
    code = re.sub(r"(?m)^for (\w+) in figures:[ \t]*\r?\n[ \t]+\1\.show\(\)[ \t]*$", "", code)
    return code.strip()


def _indice_table(expression: ast.expr, nombre: int) -> bool:
    return (
        isinstance(expression, ast.Subscript)
        and isinstance(expression.value, ast.Name) and expression.value.id == "tables"
        and isinstance(expression.slice, ast.Constant)
        and type(expression.slice.value) is int and 0 <= expression.slice.value < nombre
    )


def _valider_parametre(parametre: ast.keyword) -> None:
    if parametre.arg not in PARAMETRES:
        raise ValueError("Paramètre Plotly non autorisé.")
    valeur = ast.literal_eval(parametre.value)
    if parametre.arg == "labels":
        if not isinstance(valeur, dict) or len(valeur) > 12 or not all(
            isinstance(cle, str) and isinstance(libelle, str) and len(cle) <= 120 and len(libelle) <= 120
            for cle, libelle in valeur.items()
        ):
            raise ValueError("labels doit contenir des libellés texte courts.")
    elif parametre.arg == "nbins":
        if type(valeur) is not int or not 1 <= valeur <= 100:
            raise ValueError("nbins doit être un entier de 1 à 100.")
    elif not isinstance(valeur, str) or len(valeur) > 160:
        raise ValueError("Les paramètres Plotly attendent des chaînes courtes.")


def executer_isole(
    code: str,
    df: pd.DataFrame,
    tables: list[pd.DataFrame] | None = None,
    attendus: list[Graphique] | None = None,
) -> tuple[list[Figure], str | None]:
    """Autorise une affectation contenant uniquement des appels Plotly Express."""
    tables = tables if tables is not None else [df]
    try:
        if len(code) > 6000:
            raise ValueError("Le bloc Python dépasse 6 000 caractères.")
        arbre = ast.parse(code)
        if len(arbre.body) != 1 or not isinstance(arbre.body[0], ast.Assign):
            raise ValueError("Le code doit se limiter à une affectation figures = [...].")

        affectation = arbre.body[0]
        if (
            len(affectation.targets) != 1
            or not isinstance(affectation.targets[0], ast.Name)
            or affectation.targets[0].id != "figures"
            or not isinstance(affectation.value, ast.List)
            or not 1 <= len(affectation.value.elts) <= 3
        ):
            raise ValueError("figures doit être une liste de un à trois appels Plotly.")
        if attendus is not None and len(affectation.value.elts) != len(attendus):
            raise ValueError("Le code doit respecter le nombre de graphiques recommandé.")

        for indice, appel in enumerate(affectation.value.elts):
            if (
                not isinstance(appel, ast.Call) or not isinstance(appel.func, ast.Attribute)
                or not isinstance(appel.func.value, ast.Name) or appel.func.value.id != "px"
                or appel.func.attr not in TYPES or len(appel.args) != 1
            ):
                raise ValueError("Chaque figure doit utiliser un appel px autorisé avec sa table.")
            argument = appel.args[0]
            table_valide = _indice_table(argument, len(tables))
            if not table_valide and not (
                attendus is None and isinstance(argument, ast.Name) and argument.id == "df"
            ):
                raise ValueError("Utilisez tables[i] avec un indice valide.")
            for parametre in appel.keywords:
                _valider_parametre(parametre)

            if attendus is not None:
                spec = attendus[indice]
                valeurs = {p.arg: ast.literal_eval(p.value) for p in appel.keywords}
                axes = {"names": spec.x, "values": spec.y} if spec.type == "pie" else {
                    "x": spec.x, "y": spec.y, "color": spec.couleur
                }
                if (
                    not table_valide or argument.slice.value != indice or appel.func.attr != spec.type
                    or any(valeurs.get(cle) != valeur for cle, valeur in axes.items())
                    or valeurs.get("title") != spec.titre
                ):
                    raise ValueError("Respectez le type, la table, les axes et le titre de la recommandation.")

        espace = {"__builtins__": {}, "df": df, "tables": tables, "px": px}
        exec(compile(arbre, "<visualisation>", "exec"), espace)
        return espace["figures"], None
    except (ValueError, SyntaxError, TypeError, KeyError) as erreur:
        return [], f"{type(erreur).__name__} : {str(erreur)[:800]}"


def preparer_visualisation(
    df: pd.DataFrame,
    demande: str,
    llm=None,
    max_essais: int = 3,
    resume: str | None = None,
    premier_code: str | Callable[[Recommandation], str] | None = None,
) -> ResultatVisualisation:
    """Prépare les figures et conserve le détail des tentatives."""
    llm = llm if llm is not None else get_llm(timeout=120, max_tokens=600, max_retries=0)
    resume = resume if resume is not None else resumer(df, max_lignes=0)
    resultat = ResultatVisualisation()
    try:
        resultat.recommandation = recommander(llm, resume, demande)
        titre = re.search(r'titre\s*[«"“]\s*([^»"”]{1,140})\s*[»"”]', demande, re.IGNORECASE)
        if len(resultat.recommandation.graphiques) == 1:
            graphique = resultat.recommandation.graphiques[0]
            if titre:
                graphique.titre = titre[1].strip()
            if re.search(r"ordre d[ée]croissant|par (?:\w+ )?d[ée]croissante?", demande, re.IGNORECASE):
                graphique.ordre = "decroissant"
        tables = [_preparer_table(df, spec) for spec in resultat.recommandation.graphiques]
    except (ValueError, TypeError) as erreur:
        resultat.journal.append(f"Recommandation inutilisable : {erreur}")
        return resultat

    if callable(premier_code):
        premier_code = premier_code(resultat.recommandation)

    erreur = None
    for essai in range(1, min(max(max_essais, 1), 3) + 1):
        try:
            texte = premier_code if essai == 1 and premier_code is not None else generer_code(
                llm, resume, resultat.recommandation, erreur, resultat.code
            )
            resultat.code = extraire_code(texte)
            resultat.figures, erreur = executer_isole(
                resultat.code, df, tables, resultat.recommandation.graphiques
            )
        except (ValueError, TypeError) as probleme:
            erreur = str(probleme)
        resultat.journal.append(f"Essai {essai} : {erreur or 'exécution réussie'}")
        if erreur is None:
            break
    return resultat


def retoucher_presentation(df: pd.DataFrame, plan: dict, remarque: str) -> ResultatVisualisation | None:
    """Applique un tri et un titre explicites à un diagramme en barres déjà préparé."""
    demande = re.fullmatch(
        r'(?:trie|classe) les barres par moyenne (d[ée]croissante|croissante) '
        r'(?:et|puis) utilise (?:exactement )?le titre ["«] *([^"»]+?) *["»]\.?', remarque, re.IGNORECASE,
    )
    if demande is None:
        return None
    recommandation = Recommandation.model_validate(plan)
    if len(recommandation.graphiques) != 1 or recommandation.graphiques[0].type != "bar":
        return None
    graphique = recommandation.graphiques[0]
    graphique.ordre = "decroissant" if demande[1].casefold().startswith("d") else "croissant"
    graphique.titre = demande[2]
    try:
        table = _preparer_table(df, graphique)
    except (ValueError, TypeError):
        return None
    code = code_du_plan(recommandation)
    figures, erreur = executer_isole(code, df, [table], recommandation.graphiques)
    if erreur:
        return None
    return ResultatVisualisation(figures, ["Essai 1 : exécution réussie après le tri et le changement de titre."], code, recommandation)


def pipeline(df: pd.DataFrame, demande: str, llm=None, max_essais: int = 3):
    """Renvoie (figures, journal) indépendamment de LangGraph."""
    resultat = preparer_visualisation(df, demande, llm, max_essais)
    return resultat.figures, resultat.journal


def exporter_dashboard(figures: list[Figure], chemin: str | Path = "dashboard.html", titre: str = "Dashboard") -> str:
    """Écrit toutes les figures dans un seul HTML autonome."""
    if not figures:
        raise ValueError("Le dashboard doit contenir au moins une figure.")
    fichier = Path(chemin).resolve()
    fichier.parent.mkdir(parents=True, exist_ok=True)
    cartes = "\n".join(
        f'<section>{figure.to_html(full_html=False, include_plotlyjs=(indice == 0))}</section>'
        for indice, figure in enumerate(figures)
    )
    page = f"""<!doctype html>
<html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(titre)}</title>
<style>body{{margin:0;background:#f2f5f8;color:#18283b;font-family:system-ui,sans-serif}}
main{{margin:auto;max-width:1050px;padding:2rem 1rem}}
section{{margin:1rem 0;padding:.6rem;background:white;border-radius:.5rem}}
h1{{line-height:1.15}} p{{color:#46596d}}</style></head>
<body><main><h1>{escape(titre)}</h1>
<p>Capital Bikeshare · Washington · observations horaires de 2011 à 2012</p>
{cartes}
</main></body></html>"""
    fichier.write_text(page, encoding="utf-8")
    return str(fichier)
