# Projet 7 – Assistant RAG Puls-Events

POC d'un chatbot qui répond à des questions sur les événements culturels
en Occitanie (source : OpenAgenda), grâce à un système RAG
(Retrieval-Augmented Generation) : LangChain + Mistral + FAISS.

## Structure du projet

```
.
├── api/            # API REST (FastAPI)
├── data/           # données (brutes, nettoyées, index FAISS)
├── docs/           # rapport technique, présentation
├── notebooks/      # explorations
├── scripts/        # scripts : récupération, nettoyage, indexation
├── tests/          # tests unitaires et jeu de test annoté
├── .env.example    # modèle du fichier de clé API
├── pyproject.toml  # dépendances (géré par uv)
├── uv.lock         # versions exactes (géré par uv)
├── requirements.txt # export pip (uv export)
└── README.md
```

## Installation

Prérequis : [uv](https://docs.astral.sh/uv/) installé (il gère Python et les dépendances).

```bash
# 1. Installer Python et toutes les dépendances (crée le dossier .venv)
uv sync

# 2. Créer le fichier .env à partir du modèle, puis y mettre sa clé Mistral
copy .env.example .env      # Windows
cp .env.example .env        # Mac / Linux

# 3. Vérifier l'installation
uv run python scripts/check_env.py
```

Sans uv, on peut aussi utiliser pip :
`python -m venv .venv`, activer l'environnement, puis `pip install -r requirements.txt`.

## Utilisation

_(à compléter au fil des étapes)_
