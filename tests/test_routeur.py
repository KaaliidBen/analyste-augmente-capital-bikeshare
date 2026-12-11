import os
import unittest
from unittest.mock import patch

from src.graph import Route, construire_graphe

QUESTIONS = [
    ("Que signifie workingday selon le dictionnaire des données ?", "documentation"),
    ("Combien de locations par heure en moyenne les jours ouvrés et les autres jours ?", "analyse"),
    ("Trace un graphique comparant le nombre moyen de locations par heure selon le type de jour.", "visualisation"),
]


class TestRouteur(unittest.IsolatedAsyncioTestCase):
    async def verifier_branches(self, graphe):
        for question, destination in QUESTIONS:
            with self.subTest(destination=destination):
                config = {"configurable": {"thread_id": destination}}
                mises_a_jour = [
                    maj async for maj in graphe.astream(
                        {"messages": [{"role": "user", "content": question}]},
                        config,
                        stream_mode="updates", interrupt_after=["routeur"],
                    )
                ]
                self.assertEqual([nom for maj in mises_a_jour for nom in maj if not nom.startswith("__")], ["resumer_historique", "routeur"])
                decision = next(maj["routeur"] for maj in mises_a_jour if "routeur" in maj)
                self.assertEqual(decision["destination"], destination)
                self.assertTrue(decision["raisonnement"].strip())
                etat = await graphe.aget_state(config)
                self.assertEqual(etat.values["destination"], destination)
                self.assertEqual(etat.next, (destination,))

    async def test_aretes_conditionnelles(self):
        decisions = [
            Route(raisonnement="Justification de test.", destination=destination)
            for _, destination in QUESTIONS
        ]
        with patch("src.graph.structurer", side_effect=decisions):
            await self.verifier_branches(await construire_graphe(llm=object()))

    @unittest.skipUnless(os.getenv("TEST_ROUTEUR_OLLAMA") == "1", "Test avec Ollama à activer explicitement.")
    async def test_questions_avec_ollama(self):
        await self.verifier_branches(await construire_graphe())

    async def test_un_calcul_explicite_corrige_une_sortie_incoherente(self):
        decision = Route(destination="documentation", raisonnement="La demande exige un calcul dans le CSV.")
        config = {"configurable": {"thread_id": "calcul-explicite"}}
        with patch("src.graph.structurer", return_value=decision):
            graphe = await construire_graphe(llm=object())
            etat = await graphe.ainvoke(
                {"messages": [{"role": "user", "content": "Calcule la moyenne de cnt selon le type de jour."}]},
                config, interrupt_after=["routeur"],
            )
        self.assertEqual(etat["destination"], "analyse")
