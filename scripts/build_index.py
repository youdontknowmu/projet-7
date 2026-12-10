"""Étape 3 : découpe les événements en chunks, les vectorise avec Mistral
et construit l'index FAISS (via LangChain).

Entrée  : data/processed/events_clean.csv
Sortie  : data/index/  (fichiers index.faiss + index.pkl)

Lancement (depuis la racine du projet) :
    uv run python scripts/build_index.py --limite 200   # petit test (quelques centimes)
    uv run python scripts/build_index.py                # tout le jeu de données

Le script est "reprenable" : s'il s'arrête en route (coupure réseau...),
relancez-le, il reprend là où il en était sans repayer ce qui est déjà fait.
Pour repartir de zéro : supprimez le dossier data/index/.
"""
import argparse
import os
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_mistralai import MistralAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

ENTREE = Path("data/processed/events_clean.csv")
DOSSIER_INDEX = Path("data/index")

TAILLE_CHUNK = 1000      # caractères par chunk (la plupart des événements = 1 chunk)
CHEVAUCHEMENT = 150      # caractères répétés entre deux chunks d'un même événement
TAILLE_LOT = 500         # nombre de chunks envoyés à Mistral avant chaque sauvegarde
NB_ESSAIS = 5            # en cas de coupure réseau, nombre de nouvelles tentatives par lot


def charger_evenements(limite: int | None) -> pd.DataFrame:
    # Tout est lu comme du texte, les cases vides deviennent "" (pas de NaN)
    df = pd.read_csv(ENTREE, dtype=str, keep_default_na=False)
    if limite:
        df = df.sample(n=min(limite, len(df)), random_state=42)
    return df


def creer_chunks(df: pd.DataFrame) -> list[Document]:
    """Un événement -> un ou plusieurs chunks, chacun avec ses métadonnées."""
    decoupeur = RecursiveCharacterTextSplitter(
        chunk_size=TAILLE_CHUNK, chunk_overlap=CHEVAUCHEMENT
    )
    chunks = []
    for _, ev in df.iterrows():
        # On répète le titre, la date et le lieu en tête de chaque chunk
        # pour qu'un morceau de description garde son contexte.
        entete = f"{ev['titre']} | {ev['dates']} | {ev['ville']} ({ev['departement']})"
        morceaux = decoupeur.split_text(ev["texte"])
        for i, morceau in enumerate(morceaux):
            contenu = morceau if i == 0 else f"{entete}\n{morceau}"
            chunks.append(Document(
                id=f"{ev['uid']}-{i}",
                page_content=contenu,
                metadata={
                    "uid": ev["uid"],
                    "titre": ev["titre"],
                    "ville": ev["ville"],
                    "departement": ev["departement"],
                    "date_debut": ev["date_debut"],
                    "date_fin": ev["date_fin"],
                    "url": ev["url"],
                    "chunk": i,
                },
            ))
    return chunks


def construire_index(chunks: list[Document], embeddings) -> FAISS:
    # Reprise : si un index existe déjà, on le recharge et on saute ce qui est fait
    index = None
    deja_faits = set()
    if (DOSSIER_INDEX / "index.faiss").exists():
        index = FAISS.load_local(
            str(DOSSIER_INDEX), embeddings, allow_dangerous_deserialization=True
        )
        deja_faits = set(index.index_to_docstore_id.values())
        print(f"Index existant trouvé : {len(deja_faits)} chunks déjà vectorisés")

    restants = [c for c in chunks if c.id not in deja_faits]
    print(f"Chunks à vectoriser : {len(restants)}")

    for debut in range(0, len(restants), TAILLE_LOT):
        lot = restants[debut:debut + TAILLE_LOT]
        ids = [c.id for c in lot]
        for essai in range(1, NB_ESSAIS + 1):
            try:
                if index is None:
                    index = FAISS.from_documents(lot, embeddings, ids=ids)
                else:
                    index.add_documents(lot, ids=ids)
                break   # le lot est passé, on sort de la boucle des essais
            except Exception as erreur:
                if essai == NB_ESSAIS:
                    raise   # trop d'échecs : on s'arrête (relancer le script reprendra ici)
                attente = 10 * essai
                print(f"  Erreur ({type(erreur).__name__}), nouvel essai dans {attente} s...")
                time.sleep(attente)
        index.save_local(str(DOSSIER_INDEX))   # sauvegarde après chaque lot
        print(f"  {min(debut + TAILLE_LOT, len(restants))}/{len(restants)} chunks vectorisés")
    return index


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limite", type=int, default=None,
                        help="Nombre d'événements à indexer (pour tester)")
    args = parser.parse_args()

    load_dotenv()
    embeddings = MistralAIEmbeddings(
        model="mistral-embed", api_key=os.getenv("MISTRAL_API_KEY")
    )

    df = charger_evenements(args.limite)
    chunks = creer_chunks(df)
    print(f"{len(df)} événements -> {len(chunks)} chunks")

    t0 = time.time()
    index = construire_index(chunks, embeddings)
    print(f"Terminé en {time.time() - t0:.0f} s")
    print(f"Index : {index.index.ntotal} vecteurs de dimension {index.index.d}")
    print(f"Enregistré dans {DOSSIER_INDEX}/")
