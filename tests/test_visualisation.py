import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.donnees import charger_dataset
from src.viz_pipeline import (
    Graphique, Recommandation, executer_isole, exporter_dashboard, extraire_code, preparer_visualisation,
)


class TestVisualisation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = charger_dataset()
        cls.recommandation = Recommandation(
            raisonnement="Comparer les observations moyennes par type de jour.",
            graphiques=[Graphique(
                type="bar", x="workingday", y="cnt", aggregation="mean",
                titre="Locations par type de jour", justification="Comparer les moyennes.",
            )],
        )
        cls.code = 'figures = [px.bar(tables[0], x="workingday", y="cnt", title="Locations par type de jour")]'

    def test_execution_et_réparation(self):
        incorrect = self.code.replace('title=', 'barmode="invalide", title=')
        with patch("src.viz_pipeline.recommander", return_value=self.recommandation), patch(
            "src.viz_pipeline.generer_code", return_value=self.code,
        ) as reparer:
            resultat = preparer_visualisation(self.df, "Compare les jours.", llm=object(), premier_code=incorrect)
        self.assertEqual(len(resultat.figures), 1)
        self.assertEqual(len(resultat.journal), 2)
        self.assertIn("barmode", resultat.journal[0])
        self.assertIn("réussie", resultat.journal[1])
        self.assertIn("barmode", reparer.call_args.args[3])
        self.assertAlmostEqual(float(resultat.figures[0].data[0].y[0]), 1_000_269 / 5_514)
        self.assertAlmostEqual(float(resultat.figures[0].data[0].y[1]), 2_292_410 / 11_865)

    def test_export_multi_figures(self):
        figures, erreur = executer_isole(
            'figures = [px.histogram(df, x="cnt"), px.box(df, y="cnt")]', self.df,
        )
        self.assertIsNone(erreur)
        with tempfile.TemporaryDirectory() as dossier:
            fichier = Path(exporter_dashboard(figures, Path(dossier) / "dashboard.html"))
            page = fichier.read_text(encoding="utf-8")
        self.assertEqual(page.count('class="plotly-graph-div"'), 2)

    def test_refus_instruction_hors_du_format(self):
        figures, erreur = executer_isole('import math\nfigures = [px.histogram(df, x="cnt")]', self.df)
        self.assertEqual(figures, [])
        self.assertIn("une affectation", erreur)

    def test_extraction_ignore_seulement_le_code_affichage_attendu(self):
        reponse = 'import plotly.express as px\nfigures = [px.histogram(df, x="cnt")]\nfor figure in figures:\n    figure.show()'
        code = extraire_code(reponse)
        self.assertEqual(code, 'figures = [px.histogram(df, x="cnt")]')
        figures, erreur = executer_isole(code, self.df)
        self.assertIsNone(erreur)
        self.assertEqual(len(figures), 1)
