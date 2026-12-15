"""Pose une question au chatbot depuis le terminal.

Lancement (depuis la racine du projet) :
    uv run python scripts/ask.py "Quels concerts de jazz à Toulouse prochainement ?"
"""
import sys

from projet_7.rag import SystemeRAG

question = sys.argv[1] if len(sys.argv) > 1 else "Que faire à Montpellier ce mois-ci ?"

rag = SystemeRAG()
resultat = rag.repondre(question)

print(f"Question : {question}\n")
print(resultat["reponse"])
print("\nSources :")
for s in resultat["sources"]:
    print(f"  - {s['titre']} ({s['ville']}, {str(s['date_debut'])[:10]}) {s['url']}")
