"""Tests du système RAG (src/projet_7/rag.py), sans appeler Mistral."""
from datetime import date, datetime

import pytest

import projet_7.rag as rag
from projet_7.rag import (SystemeRAG, a_lieu_pendant, departements_cites, mois_cite,
                          prochain_week_end)

MARDI = date(2026, 12, 15)


def test_departements_cites():
    assert departements_cites("Une sortie dans le Gard ?") == ["Gard"]
    assert departements_cites("Tarn-et-Garonne ou Tarn") == ["Tarn-et-Garonne", "Tarn"]
    assert departements_cites("hautes pyrenees") == ["Hautes-Pyrénées"]
    assert departements_cites("Un concert à Toulouse") == []


def test_prochain_week_end():
    assert prochain_week_end(MARDI) == (date(2026, 12, 19), date(2026, 12, 20))
    assert prochain_week_end(date(2026, 12, 20)) == (date(2026, 12, 19), date(2026, 12, 20))


def test_mois_cite_prend_la_prochaine_occurrence():
    assert mois_cite("en janvier", MARDI) == (date(2027, 1, 1), date(2027, 1, 31))
    assert mois_cite("en décembre", MARDI) == (date(2026, 12, 1), date(2026, 12, 31))
    assert mois_cite("ce soir", MARDI) is None


def test_a_lieu_pendant_utilise_les_seances_exactes():
    m = {"date_debut": "2026-11-04 10:00:00+00:00", "date_fin": "2027-06-23 10:00:00+00:00"}
    samedi, dimanche = date(2026, 12, 19), date(2026, 12, 20)
    assert a_lieu_pendant(m, samedi, dimanche)                    # sans séances : période globale
    mercredis = [datetime(2026, 12, 16, 15), datetime(2026, 12, 23, 15)]
    assert not a_lieu_pendant(m, samedi, dimanche, mercredis)     # avec séances : pas le week-end


@pytest.fixture
def systeme(mini_index, faux_embeddings, faux_llm, monkeypatch, tmp_path):
    monkeypatch.setattr(rag, "FICHIER_EVENEMENTS", tmp_path / "absent.csv")
    return SystemeRAG(dossier_index=mini_index, embeddings=faux_embeddings, llm=faux_llm)


def test_index_charge(systeme):
    assert systeme.index.index.ntotal == 5


def test_recherche_exclut_les_evenements_passes(systeme):
    titres = [d.metadata["titre"] for d in systeme.rechercher("festival", MARDI)]
    assert "Festival passé" not in titres


def test_recherche_filtre_departement_et_week_end(systeme):
    docs = systeme.rechercher("sortie dans le Gard ce week-end", MARDI)
    assert [d.metadata["titre"] for d in docs] == ["Atelier enfants"]


def test_repondre_renvoie_reponse_et_sources(systeme):
    resultat = systeme.repondre("Que faire dans l'Hérault ?", MARDI)
    assert resultat["reponse"] == "Réponse de test."
    assert resultat["sources"][0]["titre"] == "Expo photo"
    assert len(resultat["contextes"]) >= 1


def test_question_vide_refusee(systeme):
    with pytest.raises(ValueError):
        systeme.repondre("   ")
