"""API REST du chatbot Puls-Events (FastAPI).

Lancement (depuis la racine du projet) :
    uv run uvicorn api.main:app --reload
Puis ouvrir http://127.0.0.1:8000/docs (documentation Swagger interactive).

Routes :
    GET  /health    -> l'API est-elle prête ?
    GET  /metadata  -> infos sur l'index et les modèles
    POST /ask       -> pose une question, reçoit une réponse + sources
    POST /rebuild   -> reconstruit la base vectorielle (protégée par un jeton)
"""
import os
import secrets
import shutil
import subprocess
import sys
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from projet_7.rag import DOSSIER_INDEX, MODELE_EMBEDDING, MODELE_LLM, SystemeRAG

load_dotenv()

# État partagé de l'API (le système RAG est chargé UNE fois au démarrage)
etat = {"rag": None, "erreur": None, "rebuild_en_cours": False, "dernier_rebuild": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        etat["rag"] = SystemeRAG()
    except Exception as e:          # ex. index absent : l'API démarre quand même
        etat["erreur"] = str(e)
    yield


app = FastAPI(
    title="Puls-Events – Assistant RAG",
    description="Chatbot de recommandation d'événements culturels en Occitanie "
                "(LangChain + Mistral + FAISS).",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------- Modèles de données (ce que l'API reçoit et renvoie) ----------

class Question(BaseModel):
    question: str = Field(..., min_length=3, max_length=500,
                          examples=["Quels concerts de jazz à Toulouse prochainement ?"])


class Source(BaseModel):
    titre: str | None = None
    ville: str | None = None
    date_debut: str | None = None
    url: str | None = None


class Reponse(BaseModel):
    question: str
    reponse: str
    sources: list[Source]


# ---------- Dépendances ----------

def get_rag() -> SystemeRAG:
    """Fournit le système RAG aux routes (remplaçable dans les tests)."""
    if etat["rag"] is None:
        raise HTTPException(503, f"Système RAG indisponible : {etat['erreur']}")
    return etat["rag"]


def verifier_jeton(x_api_key: str = Header(default="")) -> None:
    """Protège /rebuild : il faut envoyer l'en-tête X-API-Key = REBUILD_TOKEN (.env)."""
    attendu = os.getenv("REBUILD_TOKEN", "")
    if not attendu or not secrets.compare_digest(x_api_key, attendu):
        raise HTTPException(401, "Jeton invalide ou manquant (en-tête X-API-Key).")


# ---------- Routes ----------

@app.get("/health", summary="Vérifie que l'API est prête")
def health():
    return {"statut": "ok" if etat["rag"] else "degrade", "rag_charge": etat["rag"] is not None}


@app.get("/metadata", summary="Informations sur l'index et les modèles")
def metadata():
    nb = etat["rag"].index.index.ntotal if etat["rag"] else 0
    return {
        "nb_vecteurs": nb,
        "modele_embedding": MODELE_EMBEDDING,
        "modele_llm": MODELE_LLM,
        "zone": "Occitanie",
        "rebuild_en_cours": etat["rebuild_en_cours"],
        "dernier_rebuild": etat["dernier_rebuild"],
    }


@app.post("/ask", response_model=Reponse, summary="Pose une question au chatbot")
def ask(q: Question, rag: SystemeRAG = Depends(get_rag)):
    """Reçoit une question, cherche les événements pertinents dans FAISS
    et renvoie la réponse générée par Mistral, avec ses sources."""
    if not q.question.strip():
        raise HTTPException(422, "La question est vide.")
    try:
        resultat = rag.repondre(q.question)
    except Exception as e:
        raise HTTPException(500, f"Erreur pendant la génération : {e}")
    return Reponse(question=resultat["question"], reponse=resultat["reponse"],
                   sources=[Source(**{k: (str(v) if v is not None else None)
                                      for k, v in s.items()}) for s in resultat["sources"]])


def reconstruire(limite: int | None) -> None:
    """Relance toute la chaîne : téléchargement, nettoyage, index. Puis recharge."""
    etat["rebuild_en_cours"] = True
    try:
        commandes = [["scripts/fetch_events.py"], ["scripts/clean_events.py"],
                     ["scripts/build_index.py"] + (["--limite", str(limite)] if limite else [])]
        shutil.rmtree(DOSSIER_INDEX, ignore_errors=True)   # on repart de zéro
        for cmd in commandes:
            subprocess.run([sys.executable, *cmd], check=True)
        etat["rag"] = SystemeRAG()
        etat["erreur"] = None
        etat["dernier_rebuild"] = datetime.now().isoformat(timespec="seconds")
    except Exception as e:
        etat["erreur"] = f"Échec du rebuild : {e}"
    finally:
        etat["rebuild_en_cours"] = False


@app.post("/rebuild", status_code=202, summary="Reconstruit la base vectorielle",
          dependencies=[Depends(verifier_jeton)])
def rebuild(taches: BackgroundTasks, limite: int | None = None):
    """Lance la reconstruction en arrière-plan (environ 40 min et ~1 € pour tout l'index).
    `limite` permet de ne réindexer qu'un échantillon (pour tester).
    Attention : pendant la reconstruction, le chatbot peut être indisponible."""
    if etat["rebuild_en_cours"]:
        raise HTTPException(409, "Une reconstruction est déjà en cours.")
    taches.add_task(reconstruire, limite)
    return {"message": "Reconstruction lancée. Suivez son avancement avec GET /metadata."}
