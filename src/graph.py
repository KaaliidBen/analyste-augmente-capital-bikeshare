"""Graphe LangGraph de l'assistant Capital Bikeshare."""
import json
import re
import sys
from pathlib import Path
from typing import Annotated, Literal, TypedDict, get_args
from uuid import uuid4

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, RemoveMessage, ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt
from openai import APIConnectionError, APITimeoutError
from plotly.io import from_json
from pydantic import BaseModel, Field

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from donnees import charger_dataset  # noqa: E402
from llm import get_llm  # noqa: E402
from sortie import structurer  # noqa: E402
from viz_pipeline import exporter_dashboard, preparer_visualisation, retoucher_presentation  # noqa: E402

Destination = Literal["documentation", "analyse", "visualisation"]
CLIENT_MCP = MultiServerMCPClient({
    "analyste": {"command": sys.executable, "args": [str(SRC / "mcp_server.py")], "transport": "stdio"},
})
MAX_MESSAGES = 10
MAX_REVISIONS = 2

CONSIGNE_ROUTEUR = """Tu routes les demandes d'un assistant qui étudie Capital Bikeshare.
Choisis la branche selon le résultat demandé.

- documentation : définir un champ, expliquer une méthode ou retrouver une information dans les documents.
- analyse : calculer, filtrer ou comparer des valeurs à partir du CSV horaire.
- visualisation : produire un graphique ou un tableau de bord, même si sa préparation demande un calcul.

Un nombre cité dans un rapport relève de la documentation. Un tableau de chiffres calculés relève de l'analyse.
Une question qui demande d'expliquer un graphique déjà présent dans un rapport relève de la documentation.
Donne une justification courte en français et une seule destination.
"""

CONSIGNE_ANALYSE = """Tu analyses le CSV horaire Capital Bikeshare (Washington, 2011–2012).
Tout chiffre doit provenir d'un appel à statistiques. Réponds en français et précise l'unité.
cnt est le total des locations, hr l'heure, workingday vaut 1 pour un jour ouvré et 0 sinon.
Quand tu connais les noms des colonnes, appelle directement statistiques. Lorsque le schéma t'est utile,
appelle resumer_dataset avec max_lignes=0. Si la question dépasse les données, indique la limite."""


class Route(BaseModel):
    raisonnement: str = Field(
        min_length=1,
        description="Une phrase indiquant le résultat demandé et pourquoi la destination convient.",
    )
    destination: Destination = Field(description="documentation, analyse ou visualisation")


class EtatAssistant(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    destination: Destination
    raisonnement: str
    figures: list[str]
    code: str
    journal: list[str]
    dashboard: str | None
    recommandation: dict | None
    trace_outils: list[dict]
    resume: str
    remarque: str
    revisions: int


def _route_explicite(question: str) -> Route | None:
    texte = question.casefold()
    if re.search(r"\b(?:trace|dessine|crée|fais|génère|produis)\b.{0,60}\b(?:graphique|courbe|dashboard|diagramme|tableau de bord)\b", texte):
        return Route(destination="visualisation", raisonnement="La demande explicite est de produire un graphique ou un tableau de bord.")
    if re.search(r"\b(?:que signifie|définition de)\b", texte) or re.search(
        r"\b(?:selon|d['’]après)\s+(?:le\s+|la\s+|les\s+|l['’])?(?:dictionnaire|corpus|rapport|étude|enquête)\b",
        texte,
    ):
        return Route(destination="documentation", raisonnement="La question demande une définition ou une information tirée d’une source.")
    if re.search(r"\b(?:calcule|moyennes?|médianes?)\b", texte):
        return Route(destination="analyse", raisonnement="La question demande un calcul à partir des données du CSV.")
    return None


def derniere_question(etat: EtatAssistant) -> str:
    dernier = next(
        (message for message in reversed(etat.get("messages", [])) if isinstance(message, HumanMessage)),
        None,
    )
    question = dernier.text.strip() if dernier is not None else ""
    if not question:
        raise ValueError("Le routeur attend une question utilisateur.")
    return question


def _contexte(etat: EtatAssistant) -> str:
    historique = etat.get("messages", [])[:-1][-4:]
    lignes = [
        f"{'Utilisateur' if isinstance(message, HumanMessage) else 'Assistant'} : {message.text[:700]}"
        for message in historique if isinstance(message, (HumanMessage, AIMessage))
    ]
    return "\n".join(filter(None, [etat.get("resume", ""), *lignes]))


def _reponse_dictionnaire(question: str, passages: list[dict]) -> str | None:
    mots = set(re.findall(r"\b[a-zA-Z][a-zA-Z0-9_]*\b", question.casefold()))
    for passage in passages:
        if passage["source"] != "Readme.txt":
            continue
        parties = re.split(r"(?:^|[-+]\s+)([a-zA-Z][a-zA-Z0-9_]*)\s*:", passage["texte"])
        for champ, definition in zip(parties[1::2], parties[2::2]):
            if champ.casefold() not in mots:
                continue
            extrait = definition.strip().rstrip("+- ").strip()
            correspondance = re.fullmatch(
                r"if day is neither weekend nor holiday is (\d+), otherwise is (\d+)\.?",
                extrait, re.IGNORECASE,
            )
            if correspondance:
                ouvrable, autre = correspondance.groups()
                return (
                    f"`{champ}` vaut **{ouvrable}** un jour ouvré et **{autre}** "
                    f"le week-end ou un jour férié. ({passage['citation']})"
                )
            if extrait:
                return f"Le dictionnaire définit `{champ}` ainsi : « {extrait[:420]} ». ({passage['citation']})"
    return None


def _reponse_statistique(contenu: str | list) -> str | None:
    texte = contenu if isinstance(contenu, str) else "\n".join(
        element.get("text", "") for element in contenu if isinstance(element, dict)
    )
    lignes = texte.splitlines()
    if not lignes:
        return None

    def formater(valeur: str) -> str:
        try:
            nombre = float(valeur)
        except ValueError:
            return valeur
        precision = 0 if nombre.is_integer() else 2
        return f"{nombre:,.{precision}f}".replace(",", " ").replace(".", ",")

    analyse = re.fullmatch(r"(\w+)\(([^)]+)\)(?: par (\w+)| = (.+))", lignes[0])
    if not analyse:
        return None
    operation, colonne, groupe, valeur = analyse.groups()
    mesures = {
        "mean": "Moyenne", "median": "Médiane", "sum": "Somme",
        "min": "Minimum", "max": "Maximum", "count": "Nombre de valeurs",
    }
    titre = "Locations moyennes par heure observée" if (operation, colonne) == ("mean", "cnt") else (
        f"{mesures.get(operation, operation)} de `{colonne}`"
    )
    if groupe is None:
        return f"{titre} = **{formater(valeur)}**"

    tableau = [f"**{titre} selon `{groupe}`**", "", "| Groupe | Valeur |", "| --- | ---: |"]
    for ligne in lignes[1:]:
        categorie, separateur, resultat = ligne.partition(" = ")
        if separateur:
            libelle = categorie
            if groupe == "workingday":
                libelle = {"0": "Jour non ouvré (0)", "1": "Jour ouvré (1)"}.get(categorie, categorie)
            tableau.append(f"| {libelle} | {formater(resultat)} |")
    return "\n".join(tableau) if len(tableau) > 4 else None


async def construire_graphe(llm=None):
    """Compile l'assistant et conserve ses conversations par thread_id."""
    routeur_llm = llm if llm is not None else get_llm(timeout=90, max_tokens=220, max_retries=0)
    llm = llm if llm is not None else get_llm(timeout=150, max_tokens=610, max_retries=0)

    async def resumer_historique(etat: EtatAssistant) -> EtatAssistant:
        messages = etat.get("messages", [])
        if len(messages) <= MAX_MESSAGES:
            return {}
        anciens = messages[:-6]
        dialogue = "\n".join(f"{message.type} : {message.text[:700]}" for message in anciens)
        contenu = await llm.ainvoke(
            "Résume brièvement en français les faits, sujets et contraintes utiles pour les prochaines demandes. "
            f"Résumé précédent : {etat.get('resume', '')}\nÉchanges à condenser :\n{dialogue}"
        )
        return {
            "resume": contenu.text[:2500],
            "messages": [RemoveMessage(id=message.id) for message in anciens],
        }

    def routeur(etat: EtatAssistant) -> EtatAssistant:
        question = derniere_question(etat)
        contexte = _contexte(etat)
        consigne = f"{CONSIGNE_ROUTEUR}\nQuestion à classer : {json.dumps(question, ensure_ascii=False)}"
        if contexte:
            consigne += f"\nContexte antérieur, uniquement si la question y fait référence :\n{contexte}"
        decision = structurer(routeur_llm, Route, consigne)
        indication = _route_explicite(question)
        if indication and indication.destination != decision.destination:
            decision = indication
        return {
            "destination": decision.destination, "raisonnement": decision.raisonnement,
            "trace_outils": [], "dashboard": None, "figures": [], "code": "", "journal": [],
            "recommandation": None, "remarque": "", "revisions": 0,
        }

    async def documentation(etat: EtatAssistant) -> EtatAssistant:
        question = derniere_question(etat)
        contexte = _contexte(etat)
        requete = question
        if contexte and len(question) < 70:
            derniere = next(
                (m.text for m in reversed(etat["messages"][:-1]) if isinstance(m, HumanMessage)), ""
            )
            if derniere:
                requete = f"{question} (Sujet précédent : {derniere[:330]})"
        arguments = {"requete": requete[:500], "k": 3}
        async with CLIENT_MCP.session("analyste") as session:
            resultat = await session.call_tool("chercher_documentation", arguments)
        passages = (resultat.structuredContent or {}).get("result", [])
        trace = [{"outil": "chercher_documentation", "arguments": arguments, "resultat": passages}]
        if resultat.isError or not passages or "erreur" in passages[0]:
            raison = passages[0].get("erreur") if passages else None
            texte = raison or "Je n’ai pas trouvé de passage suffisamment proche dans le corpus."
            return {"messages": [AIMessage(content=texte)], "trace_outils": trace}

        definition = _reponse_dictionnaire(question, passages)
        if definition:
            return {"messages": [AIMessage(content=definition)], "trace_outils": trace}

        extraits = "\n\n".join(f"[{i}] {p['citation']}\n{p['texte']}" for i, p in enumerate(passages, 1))
        try:
            reponse = await llm.bind(max_tokens=160).ainvoke(
                "Réponds en français, en deux ou trois phrases, sur la seule base des extraits. "
                "Cite les extraits qui soutiennent ta réponse avec [1], [2] ou [3]. "
                "Si les extraits ne suffisent pas, indique que l’information manque."
                f"\nQuestion : {question}\nContexte : {contexte}\nExtraits :\n{extraits}"
            )
        except (APITimeoutError, APIConnectionError):
            passage = passages[0]
            texte = f"Passage retrouvé · {passage['citation']}\n\n> {passage['texte']}"
            return {"messages": [AIMessage(content=texte)], "trace_outils": trace}
        references = re.findall(r"\[(\d+)\]", reponse.text)
        if not references or any(not 1 <= int(n) <= len(passages) for n in references):
            texte = "Je n’ai pas trouvé de réponse que je puisse rattacher à une source du corpus."
        else:
            texte = re.sub(r"\[(\d+)\]", lambda m: f"({passages[int(m[1]) - 1]['citation']})", reponse.text)
        return {"messages": [AIMessage(content=texte)], "trace_outils": trace}

    async def analyse(etat: EtatAssistant) -> EtatAssistant:
        question = derniere_question(etat)
        contexte = _contexte(etat)
        async with CLIENT_MCP.session("analyste") as session:
            outils = [
                outil for outil in await load_mcp_tools(session)
                if outil.name in {"resumer_dataset", "statistiques"}
            ]
            agent = create_agent(llm, outils, system_prompt=CONSIGNE_ANALYSE)
            try:
                resultat = await agent.ainvoke(
                    {"messages": [HumanMessage(content=f"{question}\nContexte : {contexte}" if contexte else question)]},
                    {"recursion_limit": 8},
                )
            except GraphRecursionError:
                return {"messages": [AIMessage(content="La limite d’appels a été atteinte pendant le calcul.")]}
        appels = {
            appel["id"]: appel for message in resultat["messages"] if isinstance(message, AIMessage)
            for appel in message.tool_calls
        }
        trace = [
            {"outil": appels[message.tool_call_id]["name"], "arguments": appels[message.tool_call_id]["args"], "resultat": message.content}
            for message in resultat["messages"] if isinstance(message, ToolMessage)
            and message.tool_call_id in appels
        ]
        observations = [
            _reponse_statistique(appel["resultat"]) for appel in trace if appel["outil"] == "statistiques"
        ]
        chiffres = list(dict.fromkeys(observation for observation in observations if observation))
        if chiffres:
            texte = "\n\n".join(chiffres)
        else:
            texte = resultat["messages"][-1].text
            if re.search(r"\d", texte):
                texte = "Je n’ai pas obtenu de résultat chiffré vérifié dans le CSV."
        return {"messages": [AIMessage(content=texte)], "trace_outils": trace}

    async def visualisation(etat: EtatAssistant) -> EtatAssistant:
        import asyncio

        question = derniere_question(etat)
        if etat.get("remarque"):
            question += f"\nRemarque humaine à appliquer : {etat['remarque']}"
            if etat.get("recommandation"):
                question += f"\nPlan de la première version : {json.dumps(etat['recommandation'], ensure_ascii=False)}"
        arguments = {"max_lignes": 0}
        async with CLIENT_MCP.session("analyste") as session:
            reponse = await session.call_tool("resumer_dataset", arguments)
        resume = reponse.content[0].text
        trace = [{"outil": "resumer_dataset", "arguments": arguments, "resultat": resume}]
        donnees = await asyncio.to_thread(charger_dataset)
        resultat = None
        if etat.get("remarque") and etat.get("recommandation"):
            resultat = retoucher_presentation(donnees, etat["recommandation"], etat["remarque"])
        if resultat is None:
            resultat = await asyncio.to_thread(preparer_visualisation, donnees, question, llm, resume=resume)
        retour = {
            "figures": [figure.to_json() for figure in resultat.figures],
            "journal": resultat.journal, "code": resultat.code, "trace_outils": trace,
            "recommandation": resultat.recommandation.model_dump() if resultat.recommandation else None,
        }
        if not resultat.figures:
            raison = resultat.journal[-1] if resultat.journal else "Aucun graphique produit."
            retour["messages"] = [AIMessage(content=f"La visualisation a échoué. {raison}")]
        return retour

    def valider(etat: EtatAssistant) -> Command[Literal["export", "visualisation", "__end__"]]:
        choix = interrupt({
            "figures": etat["figures"], "code": etat["code"], "revision": etat.get("revisions", 0),
        })
        if choix.get("action") == "valider":
            return Command(goto="export")
        if choix.get("action") == "modifier" and choix.get("remarque", "").strip():
            if etat.get("revisions", 0) < MAX_REVISIONS:
                return Command(
                    goto="visualisation",
                    update={"remarque": choix["remarque"].strip()[:1000], "revisions": etat.get("revisions", 0) + 1},
                )
        return Command(goto=END, update={"messages": [AIMessage(content="L’export a été annulé.")], "figures": []})

    def export(etat: EtatAssistant) -> EtatAssistant:
        fichier = SRC.parent / "dashboards" / f"capital-bikeshare-{uuid4().hex[:12]}.html"
        chemin = exporter_dashboard([from_json(figure) for figure in etat["figures"]], fichier, "Capital Bikeshare")
        return {"dashboard": chemin, "messages": [AIMessage(content="Le tableau de bord validé est prêt à télécharger.")]}

    graphe = StateGraph(EtatAssistant)
    graphe.add_node("resumer_historique", resumer_historique)
    graphe.add_node("routeur", routeur)
    graphe.add_node("documentation", documentation)
    graphe.add_node("analyse", analyse)
    graphe.add_node("visualisation", visualisation)
    graphe.add_node("valider", valider)
    graphe.add_node("export", export)
    graphe.add_edge(START, "resumer_historique")
    graphe.add_edge("resumer_historique", "routeur")
    graphe.add_conditional_edges("routeur", lambda etat: etat["destination"], {nom: nom for nom in get_args(Destination)})
    graphe.add_edge("documentation", END)
    graphe.add_edge("analyse", END)
    graphe.add_conditional_edges("visualisation", lambda etat: "valider" if etat["figures"] else END, ["valider", END])
    graphe.add_edge("export", END)
    return graphe.compile(checkpointer=InMemorySaver())
