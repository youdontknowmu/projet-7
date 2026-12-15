"""Test fonctionnel de l'API : envoie de vraies requêtes à l'API lancée.

1. Dans un terminal : uv run uvicorn api.main:app
2. Dans un autre    : uv run python tests/api_test.py
"""
import requests

URL = "http://127.0.0.1:8000"

r = requests.get(f"{URL}/health", timeout=10)
print("GET /health :", r.status_code, r.json())

r = requests.get(f"{URL}/metadata", timeout=10)
print("GET /metadata :", r.status_code, r.json())

r = requests.post(f"{URL}/ask", json={"question": ""}, timeout=10)
print("POST /ask (question vide) :", r.status_code, "(attendu : 422)")

r = requests.post(f"{URL}/rebuild", timeout=10)
print("POST /rebuild sans jeton :", r.status_code, "(attendu : 401)")

question = "Quels concerts de jazz à Toulouse prochainement ?"
r = requests.post(f"{URL}/ask", json={"question": question}, timeout=120)
print("POST /ask :", r.status_code)
donnees = r.json()
print("\nRéponse :\n", donnees["reponse"])
print("\nSources :", [s["titre"] for s in donnees["sources"]])
