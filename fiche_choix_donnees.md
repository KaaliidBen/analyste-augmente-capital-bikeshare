# Fiche de choix des données

**Nom :** Khaled BENZID  
**Établissement :** Université Paris 8 Vincennes-Saint-Denis  
**Formation :** Master 2 IIA  
**Domaine :** Mobilité urbaine, locations de vélos en libre-service à Washington (2011–2012).

## Dataset

| | |
| --- | --- |
| Source | Hadi Fanaee-T (2013), [Bike Sharing](https://doi.org/10.24432/C5W894), UCI Machine Learning Repository |
| Fichier | `hour.csv`, archive [Bike Sharing](https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip) |
| Licence | CC BY 4.0 |
| Nombre de lignes | 17 379, une par date et heure observées dans le CSV |
| Colonnes numériques | `cnt` (locations totales), `casual` et `registered` (locations par type d’usager), `temp` (température normalisée), `hum` (humidité normalisée) |
| Colonnes catégorielles | `workingday` (jour ouvré ou non), `weathersit` (classe météo), `weekday` (jour de la semaine). Le fichier les encode en entiers. |

## Corpus documentaire

| Document | Lien | Pages |
| --- | --- | --- |
| Fanaee-T et Gama, *Event labeling combining ensemble detectors and background knowledge* | [PDF](https://repositorio.inesctec.pt/server/api/core/bitstreams/a3c1c933-3432-4934-9bd3-b2becf6ec6d7/content) | 15 |
| *2012 Capital Bikeshare Member Survey Report*, synthèse | [PDF](https://d21xlh2maitm24.cloudfront.net/wdc/cabi-2012surveyreport-execsum-5-15-13-revtitle.pdf?mtime=20161206135941) | 11 |
| Dictionnaire de variables UCI, `Readme.txt` | [Archive UCI](https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip) | Fichier texte |
| **Total PDF** | | **26** |

Le dictionnaire décrit les variables et l’article présente la provenance et le traitement des séries de locations. La synthèse d’enquête documente les usages déclarés par les membres en 2012. Elle donne du contexte aux volumes observés dans le CSV.

## Trois exemples de questions

| Branche | Question |
| --- | --- |
| Documentation | À quoi correspond `workingday` ? Est-ce qu’un jour férié peut avoir la valeur 1 ? Cite le dictionnaire. |
| Analyse | Quel est le nombre moyen de locations par heure observée les jours ouvrés et les jours non ouvrés ? |
| Visualisation | Compare le profil moyen sur les 24 heures pour les jours ouvrés et non ouvrés, puis la fréquentation moyenne selon la classe météo. |

*Validation de l’enseignant* ☐ validé · ☐ à revoir
