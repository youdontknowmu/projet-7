"""Teste la recherche dans l'index FAISS.

Lancement (depuis la racine du projet) :
    uv run python scripts/search_index.py "concert de jazz à Toulouse"
"""
import os
import sys

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_mistralai import MistralAIEmbeddings

load_dotenv()
question = sys.argv[1] if len(sys.argv) > 1 else "concert de jazz à Toulouse"

embeddings = MistralAIEmbeddings(model="mistral-embed", api_key=os.getenv("MISTRAL_API_KEY"))
index = FAISS.load_local("data/index", embeddings, allow_dangerous_deserialization=True)

print(f"Question : {question}\n")
resultats = index.similarity_search_with_score(question, k=5)
for rang, (doc, score) in enumerate(resultats, start=1):
    m = doc.metadata
    print(f"{rang}. {m['titre']}  [{m['ville']}, {m['departement']}]")
    print(f"   distance = {score:.3f} (plus c'est petit, plus c'est proche)")
    print(f"   début : {m['date_debut'][:10]} | {m['url']}")
    print()
