"""Configuration commune des tests (pytest la charge automatiquement).

On rend importables les scripts du dossier scripts/ (ex. clean_events),
et on fournit de "faux" modèles pour tester sans appeler Mistral (gratuit et rapide).
"""
import sys
from pathlib import Path

import pytest
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import FakeListChatModel

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "scripts"))


@pytest.fixture
def faux_embeddings():
    """Remplace mistral-embed : des vecteurs aléatoires mais reproductibles."""
    return DeterministicFakeEmbedding(size=32)


@pytest.fixture
def faux_llm():
    """Remplace mistral-small : renvoie toujours la même réponse."""
    return FakeListChatModel(responses=["Réponse de test."] * 50)


def evenement(uid, titre, departement, debut, fin):
    return Document(
        id=f"{uid}-0",
        page_content=f"Titre : {titre}\nLieu : {departement}",
        metadata={"uid": uid, "titre": titre, "ville": "Ville", "departement": departement,
                  "date_debut": f"{debut} 10:00:00+00:00", "date_fin": f"{fin} 18:00:00+00:00",
                  "url": f"https://exemple.fr/{uid}", "chunk": 0},
    )


@pytest.fixture
def mini_index(tmp_path, faux_embeddings):
    """Un petit index FAISS de 5 événements fictifs, créé dans un dossier temporaire."""
    docs = [
        evenement("1", "Concert jazz", "Haute-Garonne", "2026-12-19", "2026-12-19"),
        evenement("2", "Atelier enfants", "Gard", "2026-12-20", "2026-12-20"),
        evenement("3", "Expo photo", "Hérault", "2027-01-05", "2027-01-30"),
        evenement("4", "Festival passé", "Gard", "2025-06-01", "2025-06-03"),
        evenement("5", "Théâtre", "Ariège", "2027-04-24", "2027-04-24"),
    ]
    FAISS.from_documents(docs, faux_embeddings, ids=[d.id for d in docs]).save_local(str(tmp_path))
    return tmp_path
