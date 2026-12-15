"""Étape 2b : nettoie les événements et prépare le texte pour le RAG.

Entrée  : data/raw/events_raw.json
Sortie  : data/processed/events_clean.csv

Lancement (depuis la racine du projet) :
    uv run python scripts/clean_events.py
"""
import html
import json
import re
from pathlib import Path

import pandas as pd

ENTREE = Path("data/raw/events_raw.json")
SORTIE = Path("data/processed/events_clean.csv")

# Départements d'Occitanie, retrouvés grâce aux 2 premiers chiffres du code postal
# (la colonne "département" de la source est parfois mal écrite : "HERAULT", "Erau"...)
DEPARTEMENTS = {
    "09": "Ariège", "11": "Aude", "12": "Aveyron", "30": "Gard",
    "31": "Haute-Garonne", "32": "Gers", "34": "Hérault", "46": "Lot",
    "48": "Lozère", "65": "Hautes-Pyrénées", "66": "Pyrénées-Orientales",
    "81": "Tarn", "82": "Tarn-et-Garonne",
}


def nettoyer_html(texte) -> str:
    """Enlève les balises HTML (<p>, <br>...) et les espaces en trop."""
    if not isinstance(texte, str):
        return ""
    texte = re.sub(r"<br\s*/?>|</p>", "\n", texte)   # retours à la ligne
    texte = re.sub(r"<[^>]+>", " ", texte)           # autres balises
    texte = html.unescape(texte)                     # &amp; -> &
    texte = re.sub(r"[ \t]+", " ", texte)
    texte = re.sub(r"\s*\n\s*", "\n", texte)
    return texte.strip()


def liste_en_texte(valeur) -> str:
    """keywords_fr est une liste (ou vide) : on la transforme en texte."""
    if isinstance(valeur, list):
        return ", ".join(str(v) for v in valeur)
    return "" if pd.isna(valeur) else str(valeur)


def corriger_departement(code_postal, departement) -> str:
    """Remplace le département par celui déduit du code postal, si possible."""
    cp = str(code_postal).split(".")[0].strip().zfill(5)
    return DEPARTEMENTS.get(cp[:2], departement if isinstance(departement, str) else "")


def periode_lisible(debut, fin) -> str:
    """Ex. 'du 20/06/2026 au 21/06/2026' (heure de Paris, avec l'année)."""
    d = debut.tz_convert("Europe/Paris").strftime("%d/%m/%Y")
    f = fin.tz_convert("Europe/Paris").strftime("%d/%m/%Y")
    return f"le {d}" if d == f else f"du {d} au {f}"


def extraire_seances(timings) -> str:
    """Liste des débuts de séance, en heure de Paris, séparés par '|'.

    Un événement récurrent ("tous les samedis") a plusieurs séances : on les garde
    pour savoir précisément quand il a lieu (le LLM ne doit pas les deviner)."""
    if isinstance(timings, str):
        try:
            timings = json.loads(timings)
        except ValueError:
            return ""
    if not isinstance(timings, list):
        return ""
    debuts = pd.to_datetime([t.get("begin") for t in timings if isinstance(t, dict)],
                            utc=True, errors="coerce").dropna()
    debuts = sorted(debuts.tz_convert("Europe/Paris"))
    return "|".join(d.strftime("%Y-%m-%dT%H:%M") for d in debuts)


def construire_texte(ligne) -> str:
    """Le texte complet d'un événement, celui qui sera vectorisé."""
    morceaux = [
        f"Titre : {ligne['titre']}",
        f"Dates : {ligne['dates']} ({periode_lisible(ligne['date_debut'], ligne['date_fin'])})",
        "Lieu : " + ", ".join(x for x in [ligne["lieu"], ligne["adresse"], ligne["ville"], ligne["departement"]] if x),
        f"Résumé : {ligne['resume']}",
        f"Description : {ligne['description']}",
        f"Conditions : {ligne['conditions']}",
        f"Mots-clés : {ligne['mots_cles']}",
    ]
    # On n'écrit pas les lignes vides (ex. "Conditions : ")
    return "\n".join(m for m in morceaux if not m.endswith(": ") and not m.endswith(":  "))


def nettoyer(df: pd.DataFrame) -> pd.DataFrame:
    n0 = len(df)

    # 1. Doublons et événements sans titre
    df = df.drop_duplicates(subset="uid")
    df = df[df["title_fr"].notna() & (df["title_fr"].str.strip() != "")]

    # 2. Textes propres (sans HTML)
    out = pd.DataFrame({
        "uid": df["uid"].astype(str),
        "titre": df["title_fr"].str.strip(),
        "resume": df["description_fr"].map(nettoyer_html),
        "description": df["longdescription_fr"].map(nettoyer_html),
        "conditions": df["conditions_fr"].map(nettoyer_html),
        "mots_cles": df["keywords_fr"].map(liste_en_texte),
        "dates": df["daterange_fr"].fillna(""),
        "date_debut": pd.to_datetime(df["firstdate_begin"], utc=True, errors="coerce"),
        "date_fin": pd.to_datetime(df["lastdate_end"], utc=True, errors="coerce"),
        "lieu": df["location_name"].fillna(""),
        "adresse": df["location_address"].fillna(""),
        "ville": df["location_city"].fillna(""),
        "code_postal": df["location_postalcode"].fillna("").astype(str),
        "departement": df["location_department"].fillna(""),
        "age_min": df["age_min"],
        "age_max": df["age_max"],
        "url": df["canonicalurl"].fillna(""),
        "agenda": df["originagenda_title"].fillna(""),
        "seances": (df["timings"].map(extraire_seances) if "timings" in df
                    else ""),
    })

    # 3. On retire les événements sans aucune description ni date valide
    out = out[(out["resume"] != "") | (out["description"] != "")]
    out = out[out["date_debut"].notna() & out["date_fin"].notna()]

    # 4. Départements harmonisés grâce au code postal
    out["departement"] = [
        corriger_departement(cp, dep) for cp, dep in zip(out["code_postal"], out["departement"])
    ]

    # 5. Le texte final pour le RAG
    out["texte"] = out.apply(construire_texte, axis=1)

    print(f"Événements : {n0} au départ -> {len(out)} après nettoyage")
    return out.reset_index(drop=True)


if __name__ == "__main__":
    brut = pd.read_json(ENTREE)
    propre = nettoyer(brut)

    SORTIE.parent.mkdir(parents=True, exist_ok=True)
    propre.to_csv(SORTIE, index=False, encoding="utf-8")
    print("Fichier enregistré :", SORTIE)

    # Petit aperçu
    print("\nÉvénements par département :")
    print(propre["departement"].value_counts().to_string())
    print("\nLongueur des textes (caractères) :")
    print(propre["texte"].str.len().describe().round(0).to_string())
    print("\nExemple de texte :\n")
    print(propre["texte"].iloc[0][:800])
