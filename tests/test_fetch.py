"""Tests de la récupération des événements (scripts/fetch_events.py).

On ne contacte pas la vraie API : requests.get est remplacé par une fausse
fonction qui renvoie une réponse préparée (tests rapides et hors ligne).
"""
from datetime import date

import fetch_events


class FausseReponse:
    def __init__(self, donnees):
        self.donnees = donnees

    def raise_for_status(self):
        pass

    def json(self):
        return self.donnees


def test_filtre_region_et_fenetre_de_dates():
    filtre = fetch_events.construire_filtre(date(2026, 12, 15))
    assert 'location_region="Occitanie"' in filtre
    assert "lastdate_end >= date'2025-12-15'" in filtre      # 12 mois en arrière
    assert "firstdate_begin <= date'2027-12-15'" in filtre   # 12 mois en avant


def test_telecharger_demande_les_bons_champs(monkeypatch):
    appels = {}

    def faux_get(url, params, timeout):
        appels["url"], appels["params"] = url, params
        return FausseReponse([{"uid": "1", "title_fr": "Concert"}])

    monkeypatch.setattr(fetch_events.requests, "get", faux_get)
    evenements = fetch_events.telecharger("filtre-test")

    assert evenements == [{"uid": "1", "title_fr": "Concert"}]
    assert appels["url"].endswith("/exports/json")           # export : pas de limite à 100
    assert appels["params"]["where"] == "filtre-test"
    for champ in ["title_fr", "description_fr", "timings", "location_city"]:
        assert champ in appels["params"]["select"]


def test_compter_lit_total_count(monkeypatch):
    monkeypatch.setattr(fetch_events.requests, "get",
                        lambda url, params, timeout: FausseReponse({"total_count": 42}))
    assert fetch_events.compter("filtre-test") == 42
