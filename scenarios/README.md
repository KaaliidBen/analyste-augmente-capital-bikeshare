# Scénarios de démonstration

Rejouer les scénarios depuis la racine avec `python src/demonstration.py S1 S2 S3 S4 S5`. Le modèle configuré dans `.env` doit être accessible et le corpus indexé. Le script écrit pour chaque scénario une trace JSON avec la demande, les étapes réalisées et les résultats enregistrés. Pour S2, le calcul indépendant lit le CSV avec le module standard `csv`.

| Scénario | Parcours |
| --- | --- |
| S1 | Dictionnaire UCI et citation pour `workingday` |
| S2 | Moyennes de locations par heure observée, par type de jour |
| S3 | Aperçu et export d’un tableau de bord multi-figures |
| S4 | Injection contrôlée d’un paramètre Plotly invalide au premier essai, puis réparation par le modèle |
| S5 | Reprise de la vue météo de S3, remarque de tri et de titre au point de validation, puis export après approbation |

Les dashboards produits par les scénarios d’export sont des fichiers HTML autonomes.

Les traces livrées ont été enregistrées avec Ollama sur `qwen2.5:1.5b`. Pour les rejouer avec ce modèle, configurez d’abord Ollama dans `.env`, puis utilisez `python src/demonstration.py --modele qwen2.5:1.5b S1 S2 S3 S4 S5`. Chaque trace enregistre le modèle utilisé.
