"""Exploration de l'API OpenAgenda (via opendatasoft).

But : vérifier que l'API répond, compter les événements en Occitanie
sur notre période, et afficher les champs disponibles.

Lancement (depuis la racine du projet) :
    uv run python scripts/explore_api.py
"""
from datetime import date, timedelta

import requests

URL = (
    "https://public.opendatasoft.com/api/explore/v2.1/catalog/datasets/"
    "evenements-publics-openagenda/records"
)

# Période : les 12 derniers mois + tout ce qui est à venir
date_debut = (date.today() - timedelta(days=365)).isoformat()

# Filtre : région Occitanie, événements qui se terminent après date_debut
filtre = f'location_region="Occitanie" AND lastdate_end >= date\'{date_debut}\''

params = {"where": filtre, "limit": 3}
reponse = requests.get(URL, params=params, timeout=30)
print("Code HTTP :", reponse.status_code)
reponse.raise_for_status()

donnees = reponse.json()
print("Nombre total d'événements trouvés :", donnees["total_count"])

premier = donnees["results"][0]
print("\nChamps disponibles :")
for nom, valeur in premier.items():
    apercu = str(valeur)[:80].replace("\n", " ")
    print(f"  - {nom} : {apercu}")
