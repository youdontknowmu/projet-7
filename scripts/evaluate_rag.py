"""Évaluation automatique du chatbot sur le jeu de test annoté (avec Ragas).

Pour chaque question de tests/jeu_test.json :
  1. on interroge le système RAG (à la date de référence du jeu de test) ;
  2. on vérifie si la recherche a retrouvé l'événement attendu (score "hit") ;
  3. Ragas compare la réponse aux événements trouvés et à la réponse de référence.

Métriques Ragas (entre 0 et 1, plus c'est haut mieux c'est) :
  - faithfulness        : la réponse est-elle fidèle aux événements trouvés (pas d'invention) ?
  - answer_relevancy    : la réponse répond-elle bien à la question posée ?
  - context_precision   : les événements trouvés sont-ils pertinents (et bien classés) ?
  - context_recall      : les événements trouvés contiennent-ils les infos de la référence ?

Lancement (depuis la racine du projet) :
    uv run python scripts/evaluate_rag.py --limite 2 --debug   # petit essai, affiche les erreurs
    uv run python scripts/evaluate_rag.py                      # évaluation complète
Coût : quelques centimes (plusieurs centaines de petits appels à Mistral).
Résultats : docs/evaluation/resultats_ragas.csv et resume.json
"""
import argparse
import json
import os
import time
from datetime import date
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI, MistralAIEmbeddings
from ragas import EvaluationDataset, RunConfig, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (Faithfulness, LLMContextPrecisionWithReference,
                           LLMContextRecall, ResponseRelevancy)

from projet_7.rag import SystemeRAG

JEU_TEST = Path("tests/jeu_test.json")
SORTIE = Path("docs/evaluation")
MODELE_JUGE = "mistral-small-latest"   # le "correcteur" (large était trop lent : limites de débit)


def interroger_le_rag(jeu: dict) -> list[dict]:
    """Pose chaque question au chatbot et garde tout ce qu'il faut pour Ragas."""
    rag = SystemeRAG()
    aujourdhui = date.fromisoformat(jeu["date_reference"])
    lignes = []
    for i, q in enumerate(jeu["questions"], start=1):
        print(f"[{i}/{len(jeu['questions'])}] {q['question']}")
        r = rag.repondre(q["question"], aujourdhui=aujourdhui)
        titres = " | ".join(s["titre"] or "" for s in r["sources"])
        attendu = q["evenement_attendu"]
        lignes.append({
            "user_input": q["question"],
            "response": r["reponse"],
            "retrieved_contexts": r["contextes"],
            "reference": q["reference"],
            "type": q["type"],
            "sources": titres,
            # hit = l'événement attendu fait-il partie des sources ? (vide = pas d'attendu)
            "hit": (attendu.lower() in titres.lower()) if attendu else None,
        })
        time.sleep(1)   # on ménage la limite de requêtes de Mistral
    return lignes


def evaluer_avec_ragas(lignes: list[dict], debug: bool = False) -> pd.DataFrame:
    load_dotenv()
    cle = os.getenv("MISTRAL_API_KEY")
    juge = LangchainLLMWrapper(ChatMistralAI(model=MODELE_JUGE, api_key=cle, temperature=0))
    emb = LangchainEmbeddingsWrapper(MistralAIEmbeddings(model="mistral-embed", api_key=cle))

    dataset = EvaluationDataset.from_list([
        {k: l[k] for k in ("user_input", "response", "retrieved_contexts", "reference")}
        for l in lignes
    ])
    resultat = evaluate(
        dataset=dataset,
        # strictness=1 : la version Mistral de LangChain plante quand Ragas demande
        # plusieurs réponses d'un coup (erreur "dict += dict")
        metrics=[Faithfulness(), ResponseRelevancy(strictness=1), LLMContextPrecisionWithReference(),
                 LLMContextRecall()],
        llm=juge,
        embeddings=emb,
        # peu d'appels en parallèle + patience : évite les erreurs "trop de requêtes" (429)
        run_config=RunConfig(max_workers=2, timeout=120, max_retries=8, max_wait=30),
        raise_exceptions=debug,   # en mode debug, on s'arrête à la 1re erreur pour la voir
    )
    scores = resultat.to_pandas()
    for col in ("type", "sources", "hit"):
        scores[col] = [l[col] for l in lignes]
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limite", type=int, default=None, help="n'évaluer que N questions")
    parser.add_argument("--debug", action="store_true", help="afficher la 1re erreur Ragas")
    args = parser.parse_args()

    jeu = json.loads(JEU_TEST.read_text(encoding="utf-8"))
    if args.limite:
        jeu["questions"] = jeu["questions"][:args.limite]
    lignes = interroger_le_rag(jeu)
    t0 = time.time()
    scores = evaluer_avec_ragas(lignes, debug=args.debug)
    print(f"Évaluation Ragas : {time.time() - t0:.0f} s")

    SORTIE.mkdir(parents=True, exist_ok=True)
    scores.to_csv(SORTIE / "resultats_ragas.csv", index=False, encoding="utf-8")

    metriques = [c for c in ("faithfulness", "answer_relevancy",
                             "llm_context_precision_with_reference", "context_recall")
                 if c in scores]
    hits = scores["hit"].dropna()
    resume = {
        "date_evaluation": date.today().isoformat(),
        "nb_questions": len(scores),
        "taux_evenement_retrouve": round(float(hits.astype(float).mean()), 3) if len(hits) else None,
        "moyennes": {m: round(float(scores[m].mean()), 3) for m in metriques},
        "moyennes_par_type": scores.groupby("type")[metriques].mean().round(3).to_dict("index"),
    }
    (SORTIE / "resume.json").write_text(json.dumps(resume, ensure_ascii=False, indent=2),
                                        encoding="utf-8")

    print("\n===== RÉSULTATS =====")
    print(f"Événement attendu retrouvé : {resume['taux_evenement_retrouve']:.0%} des questions"
          if resume["taux_evenement_retrouve"] is not None else "")
    for m, v in resume["moyennes"].items():
        print(f"{m:40s} {v:.2f}")
    print("\nPar type de question :")
    print(scores.groupby("type")[metriques].mean().round(2).to_string())
    print("\nDétail par question :")
    print(scores[["user_input", "hit"] + metriques].round(2).to_string())
    print(f"\nFichiers enregistrés dans {SORTIE}/")
