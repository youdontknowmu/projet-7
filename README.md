# Projet 7 : assistant RAG Puls-Events

POC d'un assistant qui recommande des **événements culturels en Occitanie**, en répondant en français à des questions en langage naturel, par exemple « Une sortie avec des enfants dans le Gard ce week-end ? ».

Il repose sur un système **RAG** (Retrieval-Augmented Generation). La question est comparée à une base vectorielle d'événements OpenAgenda (FAISS). Le modèle Mistral rédige ensuite la réponse **uniquement à partir des événements retrouvés**, avec dates et liens. La réponse est exposée par une **API REST FastAPI**, conteneurisée avec **Docker**.

| | |
|---|---|
| Données | OpenAgenda (Opendatasoft), Occitanie, 12 mois passés et 12 mois à venir, environ 31 400 événements |
| Embeddings | `mistral-embed` (dimension 1 024), environ 42 700 chunks |
| Base vectorielle | FAISS (index exact), via LangChain |
| LLM | `mistral-small-latest` (température 0,2) |
| API | FastAPI : `/ask`, `/health`, `/metadata`, `/rebuild` |
| Qualité | 34 tests pytest, CI GitHub Actions, évaluation Ragas sur 14 questions annotées |

Livrables : [rapport technique](docs/rapport_technique.pdf) · [présentation](docs/presentation_soutenance.pptx) · [résultats de l'évaluation](docs/evaluation/)

---

## 1. Installation

Prérequis : [uv](https://docs.astral.sh/uv/), qui gère Python 3.12 et les dépendances, et une clé API [Mistral](https://console.mistral.ai/).

```bash
uv sync                                   # installe Python et les dépendances (.venv)
copy .env.example .env                    # Windows  (Mac / Linux : cp .env.example .env)
# puis ouvrir .env et renseigner MISTRAL_API_KEY (et REBUILD_TOKEN pour /rebuild)
uv run python scripts/check_env.py        # vérifie l'installation et la clé
```

Sans uv : `python -m venv .venv`, activer l'environnement, puis `pip install -r requirements.txt`.

Contenu du fichier `.env` (jamais versionné) :

```
MISTRAL_API_KEY=votre_cle_mistral
REBUILD_TOKEN=un_mot_de_passe_pour_la_route_rebuild
```

## 2. Construire la base de connaissances

Les données et l'index ne sont pas versionnés : ils se régénèrent avec 3 scripts, à lancer depuis la racine du projet.

```bash
uv run python scripts/fetch_events.py     # 1. collecte OpenAgenda   -> data/raw/events_raw.json
uv run python scripts/clean_events.py     # 2. nettoyage (pandas)    -> data/processed/events_clean.csv
uv run python scripts/build_index.py      # 3. chunks + embeddings   -> data/index/ (FAISS)
```

* `build_index.py --limite 200` construit un petit index de test, rapide et peu coûteux.
* La construction complète prend environ 40 minutes. Elle est **reprenable** : si elle est interrompue, il suffit de la relancer, et seuls les chunks manquants sont vectorisés.
* Pour tester la recherche sans le LLM : `uv run python scripts/search_index.py`.
* Pour poser une question en ligne de commande : `uv run python scripts/ask.py "Que faire à Montpellier en janvier ?"`.

## 3. Lancer l'API

**En local :**

```bash
uv run uvicorn api.main:app --reload
```

**Avec Docker** (l'index `data/index/` et `data/processed/events_clean.csv` doivent exister) :

```bash
docker compose up --build                 # construit l'image et lance le conteneur
# ou, sans compose :
docker build -t puls-events-rag .
docker run --name puls-events --env-file .env -p 8000:8000 puls-events-rag
```

La clé API n'est jamais copiée dans l'image : elle est lue dans `.env` au lancement.

Ouvrir ensuite **http://127.0.0.1:8000/docs**, la documentation Swagger interactive qui permet de tester chaque route.

## 4. Endpoints

| Route | Méthode | Paramètres | Réponse | Codes |
|---|---|---|---|---|
| `/health` | GET | aucun | `{"statut": "ok", "rag_charge": true}` | 200 |
| `/metadata` | GET | aucun | nombre de vecteurs, modèles, zone, état du dernier rebuild | 200 |
| `/ask` | POST | corps JSON `{"question": "..."}` (3 à 500 caractères) | `{"question", "reponse", "sources": [{"titre", "ville", "date_debut", "url"}]}` | 200, 422 (question invalide), 503 (index ou clé absents) |
| `/rebuild` | POST | en-tête `X-API-Key: <REBUILD_TOKEN>`, paramètre optionnel `?limite=N` | relance collecte, nettoyage et indexation en arrière-plan | 202, 401 (mauvais jeton), 409 (déjà en cours) |

### Exemple avec curl

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Quels concerts de jazz à Toulouse prochainement ?"}'
```

Sous PowerShell :

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/ask `
  -ContentType "application/json" `
  -Body '{"question": "Quels concerts de jazz à Toulouse prochainement ?"}'
```

### Exemple en Python

```python
import requests

r = requests.post("http://127.0.0.1:8000/ask",
                  json={"question": "Une sortie avec des enfants dans le Gard ce week-end ?"})
r.raise_for_status()
donnees = r.json()
print(donnees["reponse"])
for s in donnees["sources"]:
    print("-", s["titre"], "|", s["ville"], "|", s["url"])
```

### Exemple de réponse

```json
{
  "question": "Quand joue daoud à Toulouse ?",
  "reponse": "daoud joue le samedi 20/03/2027 à 19h30 à la Halle aux Grains, à Toulouse...",
  "sources": [
    {"titre": "daoud", "ville": "Toulouse", "date_debut": "2027-03-20T18:30:00+00:00",
     "url": "https://openagenda.com/shotgun/events/daoud-2588228"}
  ]
}
```

## 5. Tests

```bash
uv run pytest -v                          # 34 tests unitaires
```

| Fichier | Ce qui est testé |
|---|---|
| `tests/test_fetch.py` | récupération : filtre région et dates, appel à l'export OpenAgenda (API simulée) |
| `tests/test_clean.py` | nettoyage : HTML, doublons, départements, séances en heure de Paris |
| `tests/test_build_index.py` | vectorisation : découpage en chunks, métadonnées, reprise, nouvel essai après coupure |
| `tests/test_index.py` | cohérence de l'index réel : dimension 1 024, tous les événements indexés (ignoré si pas d'index) |
| `tests/test_rag.py` | interrogation et génération : filtres date, département, week-end, mois, réponse et sources |
| `tests/test_api.py` | API : codes de retour, validation, jeton de `/rebuild`, indisponibilité |

Les tests utilisent de **faux embeddings et un faux LLM** : ils sont gratuits, rapides et n'ont pas besoin de clé. Ils sont relancés automatiquement à chaque push par **GitHub Actions** (`.github/workflows/tests.yml`). Le résultat de la dernière exécution est dans [`docs/resultats_tests.txt`](docs/resultats_tests.txt).

Test fonctionnel de l'API lancée, avec les vrais modèles : `uv run python tests/api_test.py`.

## 6. Évaluation de la qualité des réponses

```bash
uv run python scripts/evaluate_rag.py     # environ 10 minutes, environ 0,14 € de crédit Mistral
```

Ce script compare les réponses du système à un **jeu de test annoté** (`tests/jeu_test.json` : 14 questions, réponses de référence rédigées à la main, date de référence fixée au 15/12/2026). Il utilise les métriques **Ragas** et enregistre les résultats dans `docs/evaluation/`.

| Métrique | Score moyen |
|---|---|
| Fidélité aux sources (faithfulness) | 0,84 |
| Pertinence de la réponse (answer relevancy) | 0,69 |
| Précision du contexte | 0,74 |
| Rappel du contexte | 0,93 |
| Événement attendu retrouvé | 100 % |

Les questions hors sujet font volontairement baisser la pertinence : l'assistant refuse d'y répondre. Le détail est dans le rapport technique.

## 7. Limites connues

* « Demain » et « ce soir » ne sont pas encore filtrés (seuls « ce week-end » et les mois le sont).
* Les recommandations contiennent parfois des événements peu pertinents.
* Le modèle embellit parfois une description.

## 8. Structure du dépôt

```
.
├── api/main.py              API FastAPI
├── src/projet_7/rag.py      cœur du système RAG (recherche, filtres, prompt, LLM)
├── scripts/                 collecte, nettoyage, indexation, recherche, question, évaluation
├── tests/                   tests pytest + jeu de test annoté (jeu_test.json)
├── docs/                    rapport, présentation, résultats des tests et de l'évaluation
├── data/                    raw/, processed/, index/ (générés, non versionnés)
├── .github/workflows/       intégration continue
├── Dockerfile, .dockerignore, docker-compose.yml
├── pyproject.toml, uv.lock, requirements.txt
└── .env.example
```
