import tempfile
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import plotly.graph_objects as go
from langchain_core.messages import AIMessage
from langgraph.types import Command

from src.graph import Route, _reponse_statistique, construire_graphe
from viz_pipeline import ResultatVisualisation


@asynccontextmanager
async def session_resume(_nom):
    async def appeler(_outil, _arguments):
        return SimpleNamespace(content=[SimpleNamespace(text="Schéma du CSV")])
    yield SimpleNamespace(call_tool=appeler)


class TestParcoursGraphe(unittest.IsolatedAsyncioTestCase):
    async def test_remarque_puis_export(self):
        originale = ResultatVisualisation(figures=[go.Figure(go.Bar(x=["1"], y=[2]))], code="première version")
        corrigee = ResultatVisualisation(figures=[go.Figure(go.Bar(x=["2"], y=[3]))], code="seconde version")
        decision = Route(destination="visualisation", raisonnement="La demande porte sur un graphique.")
        config = {"configurable": {"thread_id": "validation"}}

        with tempfile.TemporaryDirectory() as dossier, patch("src.graph.SRC", Path(dossier) / "src"), patch(
            "src.graph.structurer", return_value=decision,
        ), patch("src.graph.CLIENT_MCP.session", side_effect=session_resume), patch(
            "src.graph.preparer_visualisation", side_effect=[originale, corrigee],
        ) as preparer:
            graphe = await construire_graphe(llm=object())
            etat = await graphe.ainvoke({"messages": [{"role": "user", "content": "Trace les locations."}]}, config)
            self.assertTrue(etat["__interrupt__"])
            self.assertIsNone(etat["dashboard"])
            etat = await graphe.ainvoke(
                Command(resume={"action": "modifier", "remarque": "Changer la couleur."}), config,
            )
            self.assertEqual(etat["code"], "seconde version")
            self.assertEqual(etat["revisions"], 1)
            self.assertIn("Changer la couleur.", preparer.call_args.args[1])
            self.assertIsNone(etat["dashboard"])
            etat = await graphe.ainvoke(Command(resume={"action": "valider"}), config)
            self.assertTrue(Path(etat["dashboard"]).is_file())

    async def test_resume_et_isolation_des_conversations(self):
        class Modele:
            async def ainvoke(self, _consigne):
                return AIMessage(content="Résumé de la conversation.")

        decision = Route(destination="documentation", raisonnement="La demande porte sur une définition.")
        config = {"configurable": {"thread_id": "historique-long"}}
        messages = [{"role": "user", "content": f"Échange {i}"} for i in range(12)]
        with patch("src.graph.structurer", return_value=decision):
            graphe = await construire_graphe(llm=Modele())
            etat = await graphe.ainvoke({"messages": messages}, config, interrupt_after=["routeur"])
        self.assertEqual(len(etat["messages"]), 6)
        self.assertEqual(etat["messages"][-1].text, "Échange 11")
        self.assertEqual(etat["resume"], "Résumé de la conversation.")
        autre = await graphe.aget_state({"configurable": {"thread_id": "autre-conversation"}})
        self.assertFalse(autre.values)

    def test_libelles_workingday_sur_les_valeurs_mcp(self):
        message = [{"type": "text", "text": "mean(cnt) par workingday\n0 = 181.40533188248097\n1 = 193.20775389801938"}]
        texte = _reponse_statistique(message)
        self.assertIn("| Jour non ouvré (0) | 181,41 |", texte)
        self.assertIn("| Jour ouvré (1) | 193,21 |", texte)
