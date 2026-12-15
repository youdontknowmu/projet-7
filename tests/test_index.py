"""Vérifie le VRAI index FAISS (data/index) : tous les événements sont-ils indexés ?

Ces tests sont ignorés (skipped) si les données n'existent pas, par exemple sur GitHub.
"""
from pathlib import Path

import pandas as pd
import pytest
from langchain_community.vectorstores import FAISS

INDEX = Path("data/index")
CSV = Path("data/processed/events_clean.csv")
pas_de_donnees = pytest.mark.skipif(
    not (INDEX / "index.faiss").exists() or not CSV.exists(),
    reason="index ou données absents (lancer fetch, clean et build_index)",
)


@pytest.fixture(scope="module")
def index(faux_embeddings_module):
    # Pour LIRE l'index, pas besoin de Mistral : les vecteurs sont déjà dans le fichier.
    return FAISS.load_local(str(INDEX), faux_embeddings_module, allow_dangerous_deserialization=True)


@pytest.fixture(scope="module")
def faux_embeddings_module():
    from langchain_core.embeddings import DeterministicFakeEmbedding
    return DeterministicFakeEmbedding(size=1024)


@pas_de_donnees
def test_dimension_des_vecteurs(index):
    assert index.index.d == 1024          # taille des vecteurs mistral-embed


@pas_de_donnees
def test_tous_les_evenements_sont_indexes(index):
    uids_csv = set(pd.read_csv(CSV, dtype=str, usecols=["uid"])["uid"])
    uids_index = {doc.metadata["uid"] for doc in index.docstore._dict.values()}
    manquants = uids_csv - uids_index
    assert not manquants, f"{len(manquants)} événements non indexés"


@pas_de_donnees
def test_chaque_chunk_a_ses_metadonnees(index):
    for doc in list(index.docstore._dict.values())[:500]:
        for cle in ("uid", "titre", "ville", "date_debut", "date_fin", "url"):
            assert cle in doc.metadata
