"""Le coeur du chatbot : le système RAG (recherche FAISS + réponse Mistral).

Ce fichier ne contient que la "logique métier". Il sera réutilisé tel quel
par l'API (étape 5) et par les tests.

Utilisation :
    from projet_7.rag import SystemeRAG
    rag = SystemeRAG()
    resultat = rag.repondre("Un concert de jazz à Toulouse ?")
    print(resultat["reponse"])
"""
import csv
import os
import re
import unicodedata
from datetime import date, datetime, timedelta
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI, MistralAIEmbeddings

DOSSIER_INDEX = Path("data/index")
FICHIER_EVENEMENTS = Path("data/processed/events_clean.csv")   # pour les séances exactes
MODELE_EMBEDDING = "mistral-embed"
MODELE_LLM = "mistral-small-latest"   # bon rapport qualité / prix
NB_CHUNKS = 8                         # nombre de chunks donnés au LLM
NB_CANDIDATS = 3000                   # chunks examinés avant les filtres (date, département)

DEPARTEMENTS = [
    "Tarn-et-Garonne", "Haute-Garonne", "Hautes-Pyrénées", "Pyrénées-Orientales",
    "Ariège", "Aude", "Aveyron", "Gard", "Gers", "Hérault", "Lot", "Lozère", "Tarn",
]

MOIS = ["janvier", "fevrier", "mars", "avril", "mai", "juin", "juillet",
        "aout", "septembre", "octobre", "novembre", "decembre"]
JOURS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Tu es l'assistant de Puls-Events, qui recommande des événements culturels "
     "en Occitanie. Nous sommes le {aujourdhui}.{consigne_week_end}\n"

     "Réponds en français, de façon claire et chaleureuse, en t'appuyant "
     "UNIQUEMENT sur les événements fournis ci-dessous.\n"
     "- Pour chaque événement recommandé, donne son nom, sa date, sa ville et son lien.\n"
     "- Vérifie que chaque événement correspond vraiment à la demande (type, lieu, "
     "dates, public). Ne présente pas une pièce de théâtre comme un film, ni un "
     "événement du Tarn comme étant dans le Gard.\n"
     "- Si un événement ne correspond qu'en partie, propose-le comme alternative "
     "en le disant clairement.\n"
     "- Si aucun événement ne correspond, dis-le honnêtement : n'invente rien.\n"
     "- Ne déduis jamais toi-même un jour de la semaine : recopie les dates "
     "exactes fournies pour chaque événement.\n"
     "- Ne cite aucun lieu, cinéma, site web ou ressource qui n'apparaît pas dans "
     "les événements ci-dessous.\n\n"
     "Événements trouvés :\n{contexte}"),
    ("human", "{question}"),
])


def date_lisible(jour: date) -> str:
    """Ex. 'mardi 15/12/2026'."""
    return f"{JOURS[jour.weekday()]} {jour.strftime('%d/%m/%Y')}"


def calendrier(aujourdhui: date, nb_jours: int = 21) -> str:
    """Les 3 prochaines semaines, jour par jour : 'mardi 15/12/2026, mercredi 16/12/2026...'.
    Les LLM se trompent souvent sur les jours de la semaine : on les leur donne."""
    return ", ".join(date_lisible(aujourdhui + timedelta(days=i)) for i in range(nb_jours))


def prochain_week_end(aujourdhui: date) -> tuple[date, date]:
    """Samedi et dimanche à venir (ou en cours si on est le week-end)."""
    if aujourdhui.weekday() == 6:                     # dimanche
        return aujourdhui - timedelta(days=1), aujourdhui
    samedi = aujourdhui + timedelta(days=5 - aujourdhui.weekday())
    return samedi, samedi + timedelta(days=1)


def pas_encore_fini(metadata: dict, aujourdhui: date) -> bool:
    """True si l'événement n'est pas terminé (date de fin >= aujourd'hui)."""
    try:
        return datetime.fromisoformat(str(metadata.get("date_fin"))).date() >= aujourdhui
    except ValueError:
        return False


def simplifier(texte: str) -> str:
    """Minuscules, sans accents ni tirets : 'Hautes-Pyrénées' -> 'hautes pyrenees'."""
    texte = unicodedata.normalize("NFD", texte.lower())
    texte = "".join(c for c in texte if unicodedata.category(c) != "Mn")
    return texte.replace("-", " ")


def departements_cites(question: str) -> list[str]:
    """Repère les départements cités dans la question (ex. 'dans le Gard')."""
    q = simplifier(question)
    trouves = []
    for dep in DEPARTEMENTS:   # les noms longs d'abord ("Tarn-et-Garonne" avant "Tarn")
        motif = r"\b" + re.escape(simplifier(dep)) + r"\b"
        if re.search(motif, q):
            trouves.append(dep)
            q = re.sub(motif, " ", q)
    return trouves


def parle_du_week_end(question: str) -> bool:
    return re.search(r"week[ -]?end", simplifier(question)) is not None


def mois_cite(question: str, aujourdhui: date) -> tuple[date, date] | None:
    """Si la question cite un mois ("en janvier"), renvoie son 1er et dernier jour
    (la prochaine occurrence de ce mois : janvier 2027 si on est en décembre 2026)."""
    q = simplifier(question)
    for numero, nom in enumerate(MOIS, start=1):
        if re.search(r"\b" + nom + r"\b", q):
            annee = aujourdhui.year + (1 if numero < aujourdhui.month else 0)
            debut = date(annee, numero, 1)
            suivant = date(annee + (numero == 12), numero % 12 + 1, 1)
            return debut, suivant - timedelta(days=1)
    return None


def a_lieu_pendant(metadata: dict, debut: date, fin: date,
                   seances: list[datetime] | None = None) -> bool:
    """True si l'événement a lieu entre debut et fin.
    Si on connaît ses séances exactes, on regarde s'il y en a une dans la période ;
    sinon, on regarde si sa période globale (début -> fin) chevauche."""
    if seances:
        return any(debut <= s.date() <= fin for s in seances)
    try:
        d = datetime.fromisoformat(str(metadata.get("date_debut"))).date()
        f = datetime.fromisoformat(str(metadata.get("date_fin"))).date()
    except ValueError:
        return False
    return d <= fin and f >= debut


def statut(date_fin: str, aujourdhui: date) -> str:
    """'à venir / en cours' ou 'passé', selon la date de fin."""
    try:
        fin = datetime.fromisoformat(date_fin).date()
    except ValueError:
        return "date inconnue"
    return "passé" if fin < aujourdhui else "à venir ou en cours"


def periode(metadata: dict) -> str:
    """', du vendredi 18/12/2026 au samedi 19/12/2026' (jours calculés par Python)."""
    try:
        d = datetime.fromisoformat(str(metadata.get("date_debut"))).date()
        f = datetime.fromisoformat(str(metadata.get("date_fin"))).date()
    except ValueError:
        return ""
    return f", le {date_lisible(d)}" if d == f else f", du {date_lisible(d)} au {date_lisible(f)}"


def charger_seances(fichier: Path) -> dict[str, list[datetime]]:
    """uid -> liste des séances (dates et heures exactes), lue dans le CSV nettoyé."""
    if not Path(fichier).exists():
        return {}
    seances = {}
    with open(fichier, encoding="utf-8", newline="") as f:
        for ligne in csv.DictReader(f):
            valeurs = [v for v in (ligne.get("seances") or "").split("|") if v]
            if valeurs:
                seances[ligne["uid"]] = [datetime.fromisoformat(v) for v in valeurs]
    return seances


def prochaines_seances(seances: list[datetime], aujourdhui: date, nb: int = 6) -> str:
    """'vendredi 18/12/2026 à 10h00, samedi 19/12/2026 à 10h00...' (calculé par Python)."""
    a_venir = [s for s in seances if s.date() >= aujourdhui][:nb]
    return ", ".join(f"{date_lisible(s.date())} à {s.strftime('%Hh%M')}" for s in a_venir)


def formater_blocs(docs: list[Document], aujourdhui: date,
                   seances: dict | None = None) -> list[str]:
    """Un bloc de texte par chunk trouvé : statut, période, séances exactes, contenu, lien.
    C'est exactement ce que lit le LLM (et ce que Ragas doit utiliser pour l'évaluer)."""
    seances = seances or {}
    blocs = []
    for i, doc in enumerate(docs, start=1):
        m = doc.metadata
        bloc = (f"[Événement {i}] ({statut(m.get('date_fin', ''), aujourdhui)}"
                f"{periode(m)})\n")
        prochaines = prochaines_seances(seances.get(str(m.get("uid")), []), aujourdhui)
        if prochaines:
            bloc += f"Prochaines séances (dates exactes) : {prochaines}\n"
        blocs.append(bloc + f"{doc.page_content}\nLien : {m.get('url', '')}")
    return blocs


def formater_contexte(docs: list[Document], aujourdhui: date,
                      seances: dict | None = None) -> str:
    """Transforme les chunks trouvés en un texte lisible pour le LLM."""
    return "\n\n".join(formater_blocs(docs, aujourdhui, seances))


class SystemeRAG:
    """Charge l'index une seule fois, puis répond aux questions."""

    def __init__(self, dossier_index: Path = DOSSIER_INDEX, embeddings=None, llm=None):
        load_dotenv()
        cle = os.getenv("MISTRAL_API_KEY")
        # embeddings et llm peuvent être remplacés (utile pour les tests)
        self.embeddings = embeddings or MistralAIEmbeddings(model=MODELE_EMBEDDING, api_key=cle)
        self.llm = llm or ChatMistralAI(model=MODELE_LLM, api_key=cle, temperature=0.2)
        self.dossier_index = Path(dossier_index)
        self.charger_index()
        self.seances = charger_seances(FICHIER_EVENEMENTS)

    def charger_index(self) -> None:
        """(Re)charge l'index FAISS depuis le disque."""
        self.index = FAISS.load_local(
            str(self.dossier_index), self.embeddings, allow_dangerous_deserialization=True
        )
        self.chaine = PROMPT | self.llm | StrOutputParser()

    def rechercher(self, question: str, aujourdhui: date | None = None,
                   a_venir: bool = True, k: int = NB_CHUNKS) -> list[Document]:
        """Cherche les chunks les plus proches de la question, puis filtre.

        FAISS examine d'abord les NB_CANDIDATS chunks les plus proches (par le sens),
        puis on ne garde que ceux qui respectent les filtres :
        - a_venir : événement pas encore terminé ;
        - département cité dans la question (ex. "dans le Gard") ;
        - "ce week-end" : événement qui a lieu le samedi ou le dimanche qui vient.
        """
        if not a_venir:
            return self.index.similarity_search(question, k=k)
        aujourdhui = aujourdhui or date.today()
        deps = departements_cites(question)
        samedi, dimanche = prochain_week_end(aujourdhui)
        week_end = parle_du_week_end(question)
        mois = mois_cite(question, aujourdhui)

        def filtre(m: dict) -> bool:
            if not pas_encore_fini(m, aujourdhui):
                return False
            if deps and m.get("departement") not in deps:
                return False
            seances = self.seances.get(str(m.get("uid")))
            if week_end and not a_lieu_pendant(m, samedi, dimanche, seances):
                return False
            if mois and not a_lieu_pendant(m, *mois, seances):
                return False
            return True

        # On en prend plus que k, puis on garde un seul chunk par titre :
        # évite 5 fois "Rando-resto" ou 4 fois le même concert à des dates différentes.
        candidats = self.index.similarity_search(
            question, k=k * 4, fetch_k=NB_CANDIDATS, filter=filtre)
        docs, titres_vus = [], set()
        for doc in candidats:
            titre = simplifier(str(doc.metadata.get("titre", "")))
            if titre not in titres_vus:
                titres_vus.add(titre)
                docs.append(doc)
            if len(docs) == k:
                break
        # Si les filtres sont trop stricts, on se rabat sur "à venir" seulement
        if not docs:
            docs = self.index.similarity_search(
                question, k=k, fetch_k=NB_CANDIDATS,
                filter=lambda m: pas_encore_fini(m, aujourdhui),
            )
        return docs or self.index.similarity_search(question, k=k)

    def repondre(self, question: str, aujourdhui: date | None = None,
                 a_venir: bool = True) -> dict:
        """Pose une question, renvoie la réponse et les sources utilisées."""
        if not question or not question.strip():
            raise ValueError("La question est vide.")
        aujourdhui = aujourdhui or date.today()
        samedi, dimanche = prochain_week_end(aujourdhui)

        docs = self.rechercher(question, aujourdhui, a_venir)
        blocs = formater_blocs(docs, aujourdhui, self.seances)
        reponse = self.chaine.invoke({
            "question": question,
            "contexte": "\n\n".join(blocs),
            "aujourdhui": date_lisible(aujourdhui),
            # On ne parle du week-end au LLM que si la question le mentionne
            "consigne_week_end": (
                f" Le week-end dont parle la question est le samedi "
                f"{samedi.strftime('%d/%m/%Y')} et le dimanche {dimanche.strftime('%d/%m/%Y')}."
                if parle_du_week_end(question) else ""
            ),
        })

        # Une source par événement (un événement peut avoir plusieurs chunks)
        sources, vus = [], set()
        for doc in docs:
            m = doc.metadata
            if m.get("uid") not in vus:
                vus.add(m.get("uid"))
                sources.append({k: m.get(k) for k in ("titre", "ville", "date_debut", "url")})

        return {
            "question": question,
            "reponse": reponse,
            "sources": sources,
            "contextes": blocs,   # exactement ce qu'a lu le LLM (utile pour Ragas)
        }
