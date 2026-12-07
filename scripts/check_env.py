"""Vérifie que l'environnement est bien installé.

Lancement (depuis la racine du projet) :
    python scripts/check_env.py
"""
import os
import sys

print(f"Python : {sys.version.split()[0]}")

# 1. Test des imports principaux
import faiss
import pandas as pd
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_mistralai import ChatMistralAI, MistralAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from mistralai.client import Mistral

print(f"faiss {faiss.__version__} | pandas {pd.__version__}")
print("OK : tous les imports fonctionnent")

# 2. Test de la clé API (lue dans le fichier .env)
load_dotenv()
api_key = os.getenv("MISTRAL_API_KEY")
if not api_key or api_key == "votre_cle_ici":
    print("ATTENTION : pas de clé MISTRAL_API_KEY dans le fichier .env")
    sys.exit(0)

# 3. Petit test réel : on vectorise une phrase avec Mistral
embeddings = MistralAIEmbeddings(model="mistral-embed", api_key=api_key)
vecteur = embeddings.embed_query("Concert de jazz à Toulouse")
print(f"OK : la clé fonctionne, vecteur de taille {len(vecteur)}")
