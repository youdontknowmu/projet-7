"""Étape 2a : télécharge les événements OpenAgenda (Occitanie).

Période : les 12 derniers mois + les 12 prochains mois.
(On coupe à +12 mois pour écarter les fausses dates très lointaines,
par exemple des fiches "hébergement" datées en 2032.)

Résultat : data/raw/events_raw.json

Lancement (depuis la racine du projet) :
    uv run python scripts/fetch_events.py
"""
import json
from datetime import date, timedelta
from pathlib import Path

import requests

BASE = (
    "https://public.opendatasoft.com/api/explore/v2.1/catalog/datasets/"
    "evenements-publics-openagenda"
)
REGION = "Occitanie"
SORTIE = Path("data/raw/events_raw.json")

# Les champs utiles pour notre RAG (on ignore images, contacts, etc.)
CHAMPS = [
    "uid", "title_fr", "description_fr", "longdescription_fr",
    "conditions_fr", "keywords_fr", "daterange_fr",
    "firstdate_begin", "lastdate_end",
    "location_name", "location_address", "location_city",
    "location_postalcode", "location_department", "location_coordinates",
    "age_min", "age_max", "canonicalurl", "originagenda_title",
    "timings",   # toutes les séances (dates et heures exactes)
]


def construire_filtre(aujourd_hui: date) -> str:
    """Filtre : région + événements qui touchent la période voulue."""
    debut = (aujourd_hui - timedelta(days=365)).isoformat()
    fin = (aujourd_hui + timedelta(days=365)).isoformat()
    return (
        f'location_region="{REGION}"'
        f" AND lastdate_end >= date'{debut}'"
        f" AND firstdate_begin <= date'{fin}'"
    )


def compter(filtre: str) -> int:
    """Demande juste le nombre d'événements (limit=0)."""
    r = requests.get(f"{BASE}/records", params={"where": filtre, "limit": 0}, timeout=30)
    r.raise_for_status()
    return r.json()["total_count"]


def telecharger(filtre: str) -> list[dict]:
    """Télécharge tout d'un coup via l'export (pas de limite à 100)."""
    params = {"where": filtre, "select": ",".join(CHAMPS)}
    r = requests.get(f"{BASE}/exports/json", params=params, timeout=300)
    r.raise_for_status()
    return r.json()


if __name__ == "__main__":
    filtre = construire_filtre(date.today())
    print("Filtre :", filtre)
    print("Événements annoncés par l'API :", compter(filtre))

    evenements = telecharger(filtre)
    print("Événements téléchargés :", len(evenements))

    SORTIE.parent.mkdir(parents=True, exist_ok=True)
    SORTIE.write_text(json.dumps(evenements, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Fichier enregistré :", SORTIE)
