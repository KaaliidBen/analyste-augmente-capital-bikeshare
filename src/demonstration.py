"""Rejoue les scénarios de démonstration et écrit leurs traces JSON."""
import argparse
import asyncio
import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path
from uuid import uuid4

from langgraph.types import Command
from plotly.io import from_json

from donnees import RACINE, charger_dataset
from graph import construire_graphe
from llm import get_llm
from viz_pipeline import (
    Recommandation, _preparer_table, code_du_plan, executer_isole, preparer_visualisation,
)

DOSSIER = RACINE / "scenarios"
QUESTIONS = {
    "S1": "Que signifie workingday selon le dictionnaire UCI ? Un jour férié peut-il avoir la valeur 1 ?",
    "S2": "Calcule les moyennes de cnt dans le CSV en regroupant les heures observées par workingday (0 et 1).",
    "S3": "Fais un dashboard avec deux graphiques : une courbe (line) des moyennes de cnt par hr avec une couleur par workingday, et des barres des moyennes de cnt par weathersit.",
    "S4": "Trace un diagramme en barres de la moyenne de cnt par weathersit.",
    "S5": "Reprends la vue météo du tableau de bord S3 pour vérifier le tri des classes.",
}
REMARQUE = 'Trie les barres par moyenne décroissante et utilise exactement le titre "Classes météo par fréquentation".'


def ecrire(nom: str, trace: dict) -> None:
    fichier = DOSSIER / f"{nom}_trace.json"
    fichier.write_text(json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8")


def etat_public(etat: dict) -> dict:
    return {
        "messages": [{"role": m.type, "texte": m.text} for m in etat.get("messages", [])],
        "destination": etat.get("destination"),
        "justification": etat.get("raisonnement"),
        "appels_outils": etat.get("trace_outils", []),
        "recommandation": etat.get("recommandation"),
        "code": etat.get("code"),
        "journal": etat.get("journal", []),
        "titres_figures": [from_json(figure).layout.title.text for figure in etat.get("figures", [])],
    }


def moyennes_csv() -> dict:
    totaux = defaultdict(int)
    effectifs = defaultdict(int)
    with (RACINE / "data" / "hour.csv").open(newline="", encoding="utf-8") as fichier:
        for ligne in csv.DictReader(fichier):
            groupe = ligne["workingday"]
            totaux[groupe] += int(ligne["cnt"])
            effectifs[groupe] += 1
    return {
        groupe: {"locations": totaux[groupe], "heures": effectif, "moyenne": totaux[groupe] / effectif}
        for groupe, effectif in sorted(effectifs.items())
    }


def provoquer_erreur(recommandation) -> str:
    """Réutilise le plan validé et fournit une valeur de barmode invalide."""
    appels = []
    for i, g in enumerate(recommandation.graphiques):
        axes = {"names": g.x, "values": g.y} if g.type == "pie" else {"x": g.x, "y": g.y, "color": g.couleur}
        arguments = {**axes, "title": g.titre, "barmode": "mode_invalide"}
        options = ", ".join(f"{cle}={valeur!r}" for cle, valeur in arguments.items() if valeur is not None)
        appels.append(f"px.{g.type}(tables[{i}], {options})")
    return "figures = [" + ", ".join(appels) + "]"


async def reprendre_apercu_meteo(graphe, config, question):
    """Recharge le graphique météo effectivement produit dans la trace S3."""
    fichier = DOSSIER / "S3_trace.json"
    if not fichier.is_file():
        return None
    donnees = charger_dataset()
    parcours = json.loads(fichier.read_text(encoding="utf-8")).get("resultat", {})
    if not parcours.get("recommandation"):
        return None
    plan = Recommandation.model_validate(parcours["recommandation"])
    tables = [_preparer_table(donnees, graphique) for graphique in plan.graphiques]
    figures, erreur = executer_isole(parcours["code"], donnees, tables, plan.graphiques)
    if erreur:
        raise RuntimeError(erreur)
    indice = next(i for i, g in enumerate(plan.graphiques) if g.x == "weathersit")
    meteo = Recommandation(
        raisonnement="Reprise du graphique météo produit dans S3.",
        graphiques=[plan.graphiques[indice]],
    )
    await graphe.aupdate_state(config, {
        "messages": [{"role": "user", "content": question}],
        "destination": "visualisation",
        "raisonnement": "Reprise de l’aperçu météo exporté dans S3.",
        "figures": [figures[indice].to_json()],
        "code": code_du_plan(meteo), "recommandation": meteo.model_dump(), "revisions": 0,
    }, as_node="visualisation")
    return await graphe.ainvoke(None, config)


async def rejouer(graphe, nom: str, llm=None) -> None:
    question = QUESTIONS[nom]
    if nom == "S4":
        codes = []

        def premier_code(reco):
            code = provoquer_erreur(reco)
            codes.append(code)
            return code

        resultat = await asyncio.to_thread(preparer_visualisation, charger_dataset(), question, llm=llm, premier_code=premier_code)
        trace = {
            "demande": question, "modele": llm.model_name, "injection_de_test": "Valeur barmode invalide au premier essai.",
            "premier_code": codes[0] if codes else None,
            "recommandation": resultat.recommandation.model_dump() if resultat.recommandation else None,
            "code_final": resultat.code, "journal": resultat.journal, "figures_produites": len(resultat.figures),
        }
        ecrire(nom, trace)
        if not resultat.figures or len(resultat.journal) < 2:
            raise RuntimeError("Réparation non démontrée.")
        return

    config = {"configurable": {"thread_id": f"{nom}-{uuid4().hex}"}}
    resultat = await reprendre_apercu_meteo(graphe, config, question) if nom == "S5" else None
    if resultat is None:
        resultat = await graphe.ainvoke({"messages": [{"role": "user", "content": question}]}, config)
    trace = {"demande": question, "modele": llm.model_name, "premier_parcours": etat_public(resultat)}
    if nom == "S2":
        trace["verification_independante"] = moyennes_csv()
    ecrire(nom, trace)
    if nom in {"S1", "S2"}:
        branche = "documentation" if nom == "S1" else "analyse"
        if resultat["destination"] != branche or not resultat.get("trace_outils"):
            raise RuntimeError(f"Le scénario attendait un appel MCP de la branche {branche}.")
        if nom == "S1" and "Readme.txt" not in resultat["messages"][-1].text:
            raise RuntimeError("La réponse doit citer le dictionnaire UCI.")
        if nom == "S2" and not any(t["outil"] == "statistiques" for t in resultat["trace_outils"]):
            raise RuntimeError("L'agent doit appeler statistiques.")
        if nom == "S2":
            texte = resultat["messages"][-1].text
            if "| Jour non ouvré (0) | 181,41 |" not in texte or "| Jour ouvré (1) | 193,21 |" not in texte:
                raise RuntimeError("Les moyennes ou les libellés de workingday diffèrent du contrôle CSV.")
        return

    if not resultat.get("__interrupt__"):
        raise RuntimeError("Aucun aperçu à valider.")
    if nom == "S3":
        plans = resultat["recommandation"]["graphiques"]
        if len(plans) != 2 or not any(g["type"] == "line" and g["couleur"] == "workingday" for g in plans):
            raise RuntimeError("Le dashboard attendu contient deux figures, dont le profil par type de jour.")
    if nom == "S5":
        trace["premiere_decision"] = {"action": "modifier", "remarque": REMARQUE}
        resultat = await graphe.ainvoke(Command(resume=trace["premiere_decision"]), config)
        trace["corrige"] = etat_public(resultat)
        ecrire(nom, trace)
        if not resultat.get("__interrupt__"):
            raise RuntimeError("L'aperçu corrigé manque.")
        titres = trace["corrige"]["titres_figures"]
        if titres != ["Classes météo par fréquentation"]:
            raise RuntimeError(f"Titre corrigé inattendu : {titres}")

    trace["decision_finale"] = {"action": "valider"}
    resultat = await graphe.ainvoke(Command(resume=trace["decision_finale"]), config)
    if not resultat.get("dashboard"):
        raise RuntimeError("L'export n'a pas produit de fichier.")
    export = DOSSIER / f"{nom}_dashboard.html"
    shutil.copyfile(resultat["dashboard"], export)
    trace["resultat"] = etat_public(resultat)
    trace["dashboard"] = export.name
    ecrire(nom, trace)


async def main(noms: list[str], modele: str | None = None) -> int:
    DOSSIER.mkdir(exist_ok=True)
    llm = get_llm(timeout=150, max_tokens=450, max_retries=0, **({"model": modele} if modele else {}))
    graphe = await construire_graphe(llm=llm if modele else None)
    echecs = 0
    for nom in noms:
        print(nom, "en cours", flush=True)
        try:
            await rejouer(graphe, nom, llm)
        except Exception as erreur:
            echecs += 1
            print(f"{nom} : {type(erreur).__name__} : {erreur}", flush=True)
        else:
            print(nom, "vérifié", flush=True)
    return int(bool(echecs))


if __name__ == "__main__":
    arguments = argparse.ArgumentParser(description=__doc__)
    arguments.add_argument("scenarios", nargs="*", metavar="S1…S5")
    arguments.add_argument("--modele", help="Modèle du fournisseur configuré à utiliser pour cette exécution.")
    options = arguments.parse_args()
    noms = options.scenarios or list(QUESTIONS)
    if inconnus := set(noms).difference(QUESTIONS):
        arguments.error(f"Scénarios inconnus : {', '.join(sorted(inconnus))}")
    raise SystemExit(asyncio.run(main(noms, options.modele)))
