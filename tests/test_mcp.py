import asyncio
import csv
import sys
import unittest
from pathlib import Path

from langchain_mcp_adapters.client import MultiServerMCPClient

RACINE = Path(__file__).resolve().parent.parent


class TestOutilsMCP(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.client = MultiServerMCPClient({
            "analyste": {
                "transport": "stdio",
                "command": sys.executable,
                "args": [str(RACINE / "src" / "mcp_server.py")],
                "env": {
                    "DATASET_PATH": str(RACINE / "data" / "hour.csv"),
                    "CORPUS_DIR": str(RACINE / "data" / "corpus"),
                },
            },
        })

    async def test_statistiques_via_stdio(self):
        async with asyncio.timeout(90), self.client.session("analyste") as session:
            reponse = await session.call_tool(
                "statistiques", {"colonne": "cnt", "groupe_par": "workingday"}
            )
            self.assertFalse(reponse.isError)
            titre, *lignes = reponse.content[0].text.splitlines()
            self.assertEqual(titre, "mean(cnt) par workingday")
            moyennes = dict(ligne.split(" = ") for ligne in lignes)
            self.assertEqual(set(moyennes), {"0", "1"})
            self.assertAlmostEqual(float(moyennes["0"]), 1_000_269 / 5_514)
            self.assertAlmostEqual(float(moyennes["1"]), 2_292_410 / 11_865)

            cas = [
                ({"colonne": "cnt", "operation": "sum"}, "sum(cnt) = 3292679"),
                ({"colonne": "workingday", "operation": "count"}, "count(workingday) = 17379"),
                ({"colonne": "cnt", "operation": "range"}, "Opération inconnue"),
                ({"colonne": "absente"}, "Colonne inconnue"),
                ({"colonne": "cnt", "groupe_par": "absente"}, "Colonne de regroupement inconnue"),
                ({"colonne": "workingday"}, "exige une colonne numérique"),
                ({"colonne": "cnt", "groupe_par": "dteday"}, "limite de 30 groupes"),
            ]
            for arguments, attendu in cas:
                with self.subTest(arguments=arguments):
                    reponse = await session.call_tool("statistiques", arguments)
                    self.assertFalse(reponse.isError)
                    self.assertIn(attendu, reponse.content[0].text)

    async def test_resume_via_stdio(self):
        async with asyncio.timeout(90), self.client.session("analyste") as session:
            reponse = await session.call_tool("resumer_dataset", {"max_lignes": 3})
            self.assertFalse(reponse.isError)
            resume = reponse.content[0].text
            self.assertIn("17379 lignes, 17 colonnes.", resume)
            self.assertIn("workingday (category) [0, 1]", resume)
            self.assertIn("dteday (datetime64[", resume)

            _, _, stats, extrait = resume.split("\n\n")
            _, minimum, mediane, moyenne, maximum = next(
                ligne.split() for ligne in stats.splitlines() if ligne.startswith("cnt ")
            )
            self.assertEqual((float(minimum), float(mediane), float(maximum)), (1, 142, 977))
            self.assertAlmostEqual(float(moyenne), 3_292_679 / 17_379, places=3)

            titre, *lignes = extrait.splitlines()
            self.assertEqual(titre, "Échantillon (3 lignes)")
            champs, *observations = csv.reader(lignes)
            self.assertEqual(len(champs), 17)
            self.assertEqual(len(observations), 3)
            self.assertTrue(all(len(ligne) == len(champs) for ligne in observations))

            for arguments, taille in [({}, 10), ({"max_lignes": 500}, 10), ({"max_lignes": -1}, 0)]:
                with self.subTest(arguments=arguments):
                    reponse = await session.call_tool("resumer_dataset", arguments)
                    self.assertFalse(reponse.isError)
                    texte = reponse.content[0].text
                    if taille:
                        titre, *lignes = texte.split("\n\n")[-1].splitlines()
                        self.assertEqual(titre, f"Échantillon ({taille} lignes)")
                        self.assertEqual(len(lignes), taille + 1)
                    else:
                        self.assertNotIn("Échantillon", texte)
                        self.assertIn("Statistiques numériques", texte)

    async def test_recherche_documentaire_via_stdio(self):
        async with asyncio.timeout(90), self.client.session("analyste") as session:
            reponse = await session.call_tool("chercher_documentation", {"requete": " "})
            self.assertFalse(reponse.isError)
            erreur, = reponse.structuredContent["result"]
            self.assertIn("question doit contenir", erreur["erreur"])

            if not (RACINE / "chroma_db" / "chroma.sqlite3").is_file():
                self.skipTest("Index local absent. Lancez python src/rag.py.")

            reponse = await session.call_tool("chercher_documentation", {
                "requete": "Que signifie workingday ? Un jour férié peut-il avoir la valeur 1 ?",
                "k": 4,
            })
            self.assertFalse(reponse.isError)
            passages = reponse.structuredContent["result"]
            self.assertTrue(passages)
            self.assertLessEqual(len(passages), 4)
            self.assertFalse(any("erreur" in passage for passage in passages), passages)

            meilleur = passages[0]
            self.assertEqual(meilleur["source"], "Readme.txt")
            self.assertIsNone(meilleur["page"])
            self.assertEqual(meilleur["citation"], "Readme.txt")
            self.assertIn("workingday", meilleur["texte"])
            self.assertIn("neither weekend nor holiday", meilleur["texte"])
            scores = [passage["score"] for passage in passages]
            self.assertEqual(scores, sorted(scores, reverse=True))

            reponse = await session.call_tool("chercher_documentation", {
                "requete": "Combien de membres ont répondu à l'enquête Capital Bikeshare de 2012 et quel était le taux de réponse ?",
            })
            self.assertFalse(reponse.isError)
            passages = reponse.structuredContent["result"]
            self.assertTrue(any(
                passage.get("citation") == "capital-bikeshare-enquete-2012.pdf, p. 2"
                and passage["page"] == 2 and "3,731" in passage["texte"] and "34%" in passage["texte"]
                for passage in passages
            ))

            reponse = await session.call_tool("chercher_documentation", {
                "requete": "Quelle est la composition chimique de l’atmosphère de Neptune ?",
            })
            self.assertFalse(reponse.isError)
            self.assertEqual(reponse.structuredContent["result"], [])
