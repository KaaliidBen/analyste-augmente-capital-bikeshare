import unittest
from pathlib import Path

from src.donnees import charger_dataset

CSV = Path(__file__).resolve().parent.parent / "data" / "hour.csv"


class TestDonnees(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.donnees = charger_dataset(CSV)

    def test_format_du_dataset(self):
        self.assertEqual(self.donnees.shape, (17379, 17))
        self.assertEqual(self.donnees["dteday"].min().date().isoformat(), "2011-01-01")
        self.assertEqual(self.donnees["dteday"].max().date().isoformat(), "2012-12-31")
        self.assertEqual(list(self.donnees["workingday"].cat.categories), [0, 1])
        self.assertEqual(list(self.donnees["weathersit"].cat.categories), [1, 2, 3, 4])

    def test_moyennes_horaires_par_type_de_jour(self):
        moyennes = self.donnees.groupby("workingday", observed=True)["cnt"].mean()

        # Totaux et effectifs calculés avec le lecteur CSV standard.
        self.assertAlmostEqual(moyennes[0], 1_000_269 / 5_514)
        self.assertAlmostEqual(moyennes[1], 2_292_410 / 11_865)
