"""Tests de l'API (api/main.py), avec un faux système RAG (pas d'appel à Mistral)."""
import pytest
from fastapi.testclient import TestClient

import api.main as api_main
from api.main import app, get_rag


class FauxRAG:
    class index:                       # imite rag.index.index.ntotal
        class index:
            ntotal = 3

    def repondre(self, question):
        return {"question": question, "reponse": "Voici un concert.",
                "sources": [{"titre": "Concert", "ville": "Toulouse",
                             "date_debut": "2026-12-19", "url": "https://x"}],
                "contextes": ["..."]}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api_main, "SystemeRAG", FauxRAG)       # le démarrage charge le faux RAG
    monkeypatch.setenv("REBUILD_TOKEN", "secret")
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json() == {"statut": "ok", "rag_charge": True}


def test_metadata(client):
    assert client.get("/metadata").json()["nb_vecteurs"] == 3


def test_ask_renvoie_reponse_et_sources(client):
    r = client.post("/ask", json={"question": "Un concert à Toulouse ?"})
    assert r.status_code == 200
    assert r.json()["reponse"] == "Voici un concert."
    assert r.json()["sources"][0]["ville"] == "Toulouse"


@pytest.mark.parametrize("corps", [{}, {"question": ""}, {"question": "x" * 501}])
def test_ask_refuse_les_mauvaises_requetes(client, corps):
    assert client.post("/ask", json=corps).status_code == 422


def test_rebuild_protege_par_jeton(client):
    assert client.post("/rebuild").status_code == 401
    assert client.post("/rebuild", headers={"X-API-Key": "mauvais"}).status_code == 401


def test_ask_indisponible_si_rag_absent(client):
    app.dependency_overrides[get_rag] = lambda: (_ for _ in ()).throw(
        api_main.HTTPException(503, "indisponible"))
    try:
        assert client.post("/ask", json={"question": "Bonjour ?"}).status_code == 503
    finally:
        app.dependency_overrides.clear()
