"""Tests du nettoyage des données (scripts/clean_events.py)."""
import json

import pandas as pd

from clean_events import corriger_departement, extraire_seances, nettoyer, nettoyer_html


def test_nettoyer_html_enleve_les_balises():
    assert nettoyer_html("<p>Jazz &amp; blues</p><p>Entrée libre</p>") == "Jazz & blues\nEntrée libre"


def test_nettoyer_html_valeur_vide():
    assert nettoyer_html(None) == ""


def test_departement_corrige_par_code_postal():
    assert corriger_departement("34000", "HERAULT") == "Hérault"
    assert corriger_departement("9000", "ariege") == "Ariège"      # 09000 écrit sans le 0
    assert corriger_departement("", "Gard") == "Gard"              # pas de code : on garde


def test_extraire_seances_heure_de_paris():
    timings = json.dumps([{"begin": "2026-12-19T09:30:00+00:00", "end": "x"},
                          {"begin": "2026-12-16T14:00:00+00:00", "end": "x"}])
    # triées, et converties en heure de Paris (UTC+1 en hiver)
    assert extraire_seances(timings) == "2026-12-16T15:00|2026-12-19T10:30"


def _brut(**valeurs):
    ligne = {"uid": 1, "title_fr": "Concert", "description_fr": "Super",
             "longdescription_fr": "<p>Jazz</p>", "conditions_fr": None, "keywords_fr": ["jazz"],
             "daterange_fr": "Samedi 19 décembre", "firstdate_begin": "2026-12-19T19:00:00+00:00",
             "lastdate_end": "2026-12-19T22:00:00+00:00", "location_name": "Salle",
             "location_address": "rue X", "location_city": "Toulouse", "location_postalcode": "31000",
             "location_department": "Haute-Garonne", "age_min": None, "age_max": None,
             "canonicalurl": "https://x", "originagenda_title": "Agenda", "timings": None}
    ligne.update(valeurs)
    return ligne


def test_nettoyer_supprime_doublons_et_evenements_incomplets():
    brut = pd.DataFrame([
        _brut(),
        _brut(),                                         # doublon
        _brut(uid=2, title_fr=None),                     # sans titre
        _brut(uid=3, description_fr=None, longdescription_fr=None),   # sans description
    ])
    propre = nettoyer(brut)
    assert list(propre["uid"]) == ["1"]


def test_texte_contient_titre_date_et_lieu():
    texte = nettoyer(pd.DataFrame([_brut()]))["texte"].iloc[0]
    assert "Titre : Concert" in texte
    assert "19/12/2026" in texte          # l'année a bien été ajoutée
    assert "Toulouse" in texte
