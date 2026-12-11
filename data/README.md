# Données

Le fichier `hour.csv` contient les comptages horaires de locations de Capital Bikeshare à Washington, du 1er janvier 2011 au 31 décembre 2012. Il contient 17 379 lignes et 17 colonnes. Certaines heures ne figurent pas dans le CSV. Une moyenne par heure observée divise le total par le nombre de lignes du groupe.

## Source tabulaire

Fanaee-T, H. (2013). *Bike Sharing* [Dataset]. UCI Machine Learning Repository. [DOI](https://doi.org/10.24432/C5W894). Licence CC BY 4.0.

Télécharger l’[archive UCI](https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip). Placer `hour.csv` dans `data/` et `Readme.txt` dans `data/corpus/`. `DATASET_PATH=data/hour.csv` sélectionne le fichier dans `.env`.

## Corpus documentaire

Placer ces deux PDF dans `data/corpus/`. Ils restent en local pour l’indexation.

- `fanaee-gama-2014.pdf` — article des auteurs, 15 pages. [PDF](https://repositorio.inesctec.pt/server/api/core/bitstreams/a3c1c933-3432-4934-9bd3-b2becf6ec6d7/content)
- `capital-bikeshare-enquete-2012.pdf` — synthèse de l’enquête auprès des membres, 11 pages. [PDF](https://d21xlh2maitm24.cloudfront.net/wdc/cabi-2012surveyreport-execsum-5-15-13-revtitle.pdf?mtime=20161206135941)

Le dictionnaire UCI explique les colonnes. L’article décrit la série de locations et la synthèse apporte du contexte sur les pratiques déclarées par les membres. La base vectorielle `chroma_db/` est générée localement.

Une fois le corpus en place, lancer `python src/rag.py` depuis la racine du projet. Le premier lancement télécharge le modèle d’embeddings multilingue dans `chroma_db/`. Relancer la commande après une modification du corpus pour que le serveur retrouve la collection correspondant aux documents.
