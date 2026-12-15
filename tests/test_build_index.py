"""Tests de la vectorisation (scripts/build_index.py) : découpage en chunks,
construction de l'index FAISS, reprise après interruption.

Les embeddings Mistral sont remplacés par de faux embeddings (voir conftest.py).
"""
import pandas as pd
from langchain_core.embeddings import Embeddings

import build_index


def evenements(nb_caracteres=300):
    return pd.DataFrame([
        {"uid": "1", "titre": "Concert de jazz", "dates": "20/03/2027", "ville": "Toulouse",
         "departement": "Haute-Garonne", "date_debut": "2027-03-20", "date_fin": "2027-03-20",
         "url": "https://exemple.fr/1", "texte": "Concert de jazz à Toulouse. " + "x" * nb_caracteres},
        {"uid": "2", "titre": "Atelier enfants", "dates": "19/12/2026", "ville": "Alès",
         "departement": "Gard", "date_debut": "2026-12-19", "date_fin": "2026-12-19",
         "url": "https://exemple.fr/2", "texte": "Atelier pour les enfants à Alès."},
    ])


def test_un_texte_court_donne_un_seul_chunk():
    chunks = build_index.creer_chunks(evenements(nb_caracteres=100))
    assert [c.id for c in chunks] == ["1-0", "2-0"]


def test_un_texte_long_est_decoupe_avec_entete_repete():
    chunks = build_index.creer_chunks(evenements(nb_caracteres=2500))
    du_concert = [c for c in chunks if c.metadata["uid"] == "1"]
    assert len(du_concert) >= 3                               # 2 500 caractères > 1 000
    for c in du_concert[1:]:                                  # chunks suivants : en-tête répété
        assert c.page_content.startswith("Concert de jazz | 20/03/2027 | Toulouse")


def test_metadonnees_des_chunks():
    chunk = build_index.creer_chunks(evenements())[1]
    assert chunk.metadata["departement"] == "Gard"
    assert chunk.metadata["url"] == "https://exemple.fr/2"
    assert chunk.metadata["chunk"] == 0


def test_construction_puis_reprise(tmp_path, monkeypatch, faux_embeddings):
    monkeypatch.setattr(build_index, "DOSSIER_INDEX", tmp_path)
    chunks = build_index.creer_chunks(evenements())

    index = build_index.construire_index(chunks[:1], faux_embeddings)
    assert index.index.ntotal == 1
    assert (tmp_path / "index.faiss").exists()                # sauvegardé sur disque

    # Relance avec tous les chunks : seul le manquant est ajouté
    index = build_index.construire_index(chunks, faux_embeddings)
    assert index.index.ntotal == 2


class EmbeddingsCapricieux(Embeddings):
    """Faux embeddings qui échouent au premier appel (coupure réseau simulée)."""

    def __init__(self, vrais):
        self.vrais, self.appels = vrais, 0

    def embed_documents(self, textes):
        self.appels += 1
        if self.appels == 1:
            raise ConnectionError("coupure réseau simulée")
        return self.vrais.embed_documents(textes)

    def embed_query(self, texte):
        return self.vrais.embed_query(texte)


def test_nouvel_essai_apres_une_coupure(tmp_path, monkeypatch, faux_embeddings):
    monkeypatch.setattr(build_index, "DOSSIER_INDEX", tmp_path)
    monkeypatch.setattr(build_index.time, "sleep", lambda s: None)   # pas d'attente réelle
    capricieux = EmbeddingsCapricieux(faux_embeddings)
    index = build_index.construire_index(build_index.creer_chunks(evenements()), capricieux)
    assert index.index.ntotal == 2
    assert capricieux.appels == 2                             # 1 échec + 1 réussite
