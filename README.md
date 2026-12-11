# Mini-projet — Analyste de données augmenté

**Agentic DataViz** et **Agentic AI** · Master 2 I2A · Université Paris 8<br>
**Enseignant :** Pr Mehdi Ammi — Laboratoire LIASD (EA 4383)<br>
**Version :** novembre 2026 · **Travail individuel**

*Note sur l'usage de l'IA : le contenu pédagogique (objectifs, progression, exercices, solutions) a été conçu par l'auteur. Claude Code (Anthropic) a été utilisé pour la mise en forme des documents.*

---

## En une phrase

Vous construisez un assistant qui répond en langage naturel sur un domaine de votre choix : il **cherche dans une documentation** et cite ses sources, **analyse un dataset** pour répondre à une question chiffrée, et **produit automatiquement un dashboard**. Tous ses outils sont servis par **votre serveur MCP**.

Ce projet donne **deux notes sur 20** : une pour **Agentic DataViz**, une pour **Agentic AI**. Il se termine par une **démonstration en direct** : l'enseignant pose ses propres questions à votre assistant, puis vous interroge sur vos choix (voir [08 — Démonstration et questions](docs/08_demonstration.md)).

## Architecture

```mermaid
flowchart TD
    U[Interface Streamlit] --> G[StateGraph LangGraph<br/>mémoire par thread_id]
    G --> R{Routeur<br/>sortie Pydantic + raisonnement}
    R -->|documentation| D[Agent RAG]
    R -->|analyse| A[Agent ReAct d'analyse]
    R -->|visualisation| V[Pipeline de visualisation]
    D --> M[(Serveur MCP)]
    A --> M
    V --> M
    V --> P[spec JSON → code Plotly → exécution isolée<br/>→ boucle de réparation]
    P --> H{Validation humaine<br/>interrupt}
    H -->|ok| DB[Dashboard HTML]
    H -->|remarque| P
```

## Documentation

| Document | Contenu |
| --- | --- |
| [01 — Cahier des charges](docs/01_cahier_des_charges.md) | objectifs, composants à réaliser, règles |
| [02 — Choix des données](docs/02_choix_des_donnees.md) | exigences, exemples, fiche de choix à faire valider |
| [03 — Architecture](docs/03_architecture.md) | graphe, état, routeur, contrats des outils MCP, pipeline |
| [04 — Livrables](docs/04_livrables.md) | code, scénarios de démonstration, rapport |
| [05 — Évaluation](docs/05_evaluation.md) | les deux grilles (DataViz et Agentic AI) et les attendus |
| [06 — Guide technique](docs/06_guide_technique.md) | installation, versions, erreurs fréquentes |
| [07 — Notions et séances](docs/07_notions.md) | où revoir chaque notion dans les deux cours |
| [08 — Démonstration et questions](docs/08_demonstration.md) | déroulement de la démonstration, exemples de questions posées à l'assistant et à l'étudiant |

## Données du projet

Le projet étudie les locations horaires de Capital Bikeshare à Washington (2011–2012). La [fiche de choix](fiche_choix_donnees.md) présente le dataset et les trois premières questions. Les [instructions pour les données](data/README.md) indiquent où récupérer le CSV et le corpus.

## Démarrage rapide sous Windows

Depuis la racine du mini-projet, dans PowerShell :

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Par défaut, le projet utilise Qwen 3.8 27B via Groq. Créez une [clé Groq](https://console.groq.com/keys) et renseignez `LLM_API_KEY` dans votre fichier `.env`. Chaque utilisateur utilise sa propre clé. Le [guide technique](docs/06_guide_technique.md#modèle) décrit les quotas et la configuration pour Ollama.

Suivez ensuite les [instructions pour le CSV et le corpus](data/README.md).

```powershell
.\.venv\Scripts\python.exe src\check_setup.py
.\.venv\Scripts\python.exe src\rag.py
.\.venv\Scripts\python.exe -m streamlit run src\app.py
```

Dans Streamlit, poser une question. Pour un tableau de bord, vérifier les figures de l’aperçu puis choisir **Valider**, **Demander une correction** ou **Annuler**. Le bouton de téléchargement apparaît après validation. Chaque nouvelle conversation utilise son propre historique.

### Tests et scénarios

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe src\demonstration.py S1 S2 S3 S4 S5
```

Le script rejoue les scénarios avec le modèle configuré et écrit les résultats dans [scenarios/](scenarios/). Les traces livrées ont été enregistrées avec Ollama sur `qwen2.5:1.5b`. Pour activer le test du routeur avec le fournisseur configuré, exécutez `$env:TEST_ROUTEUR_LLM = "1"` avant les tests. Les vérifications documentaires utilisent l’index construit par `src/rag.py`.

### Pipeline DataViz seul

```powershell
.\.venv\Scripts\python.exe -c "import sys; sys.path.insert(0, 'src'); from donnees import charger_dataset; from viz_pipeline import pipeline, exporter_dashboard; f, j = pipeline(charger_dataset(), 'Deux graphiques sur les locations par heure et par météo.'); print(j); f and exporter_dashboard(f)"
```

`pipeline` renvoie les figures et le journal des essais. La préparation des agrégats est effectuée en Pandas. L’exécuteur accepte une liste bornée d’appels Plotly Express et vérifie leur conformité au plan validé.

## Livrables

- [Rapport de trois pages](rapport.pdf)
- [Traces des scénarios S1 à S5 et exports HTML](scenarios/README.md)

## Structure du dépôt

```
mini-projet-analyste-augmente/
├── README.md                 ce fichier
├── docs/                     documentation du projet
├── templates/                fiche de choix, scénarios, rapport (à recopier)
├── src/
│   ├── llm.py                accès au LLM (fourni)
│   ├── check_setup.py        vérification de l'installation (fourni)
│   ├── sortie.py             sortie structurée et erreurs du fournisseur
│   ├── mcp_server.py         serveur MCP (données et documentation)
│   ├── rag.py                indexation et recherche documentaire
│   ├── viz_pipeline.py       pipeline de visualisation
│   ├── graph.py              graphe LangGraph, routeur, validation
│   └── app.py                interface Streamlit
├── data/                     vos données (non commitées si volumineuses)
├── scenarios/                traces de vos 5 scénarios
├── requirements.txt
├── .env.example
└── .gitignore
```

## Calendrier

| Étape | Date |
| --- | --- |
| Validation de la fiche de choix des données | *à préciser* |
| Séance de travail encadrée | *à préciser* |
| Dépôt sur Moodle (lien du dépôt Git, rapport PDF, traces) | *à préciser* |
| Démonstration individuelle (15 min) | *à préciser* |

## Règles essentielles

- Travail **individuel**.
- Vérifiez les quotas de votre compte Groq. Si vous choisissez une offre payante, configurez un plafond de dépense.
- Le fichier `.env` contient vos clés : **ne le commitez jamais**.
- Toute boucle est **bornée** (essais, `recursion_limit`, `max_tokens`) ; le code généré n'est **jamais** exécuté sans isolation.
