# Image Docker de l'API Puls-Events (RAG : LangChain + Mistral + FAISS)
#
# Construire l'image :  docker build -t puls-events-rag .
# Lancer l'API      :  docker run --env-file .env -p 8000:8000 puls-events-rag
# Puis ouvrir       :  http://127.0.0.1:8000/docs

# 1. Base : un Python 3.12 léger
FROM python:3.12-slim

# 2. Dossier de travail dans le conteneur
WORKDIR /app

# 3. Installation des dépendances (copiées en premier pour profiter du cache Docker :
#    si seul le code change, cette étape longue n'est pas refaite)
COPY pyproject.toml README.md requirements.txt ./
COPY src ./src
RUN pip install --no-cache-dir -r requirements.txt

# 4. Le code de l'API et les scripts (utiles pour /rebuild)
COPY api ./api
COPY scripts ./scripts

# 5. La base vectorielle déjà construite + les séances exactes des événements
#    (on n'embarque PAS la clé API : elle est fournie au lancement avec --env-file)
COPY data/index ./data/index
COPY data/processed/events_clean.csv ./data/processed/events_clean.csv

# 6. L'API écoute sur le port 8000
EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
