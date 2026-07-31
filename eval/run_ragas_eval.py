"""
Runs RAGAS faithfulness + answer-relevancy scoring on the "rag" and
"hybrid" cases in the eval set, using Groq as the judge LLM (wrapped
for LangChain/RAGAS compatibility) and the same bge-small embeddings
used elsewhere in the project.

Usage:
    python eval/run_ragas_eval.py
"""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import json
from dotenv import load_dotenv

load_dotenv()

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from ragas import evaluate, EvaluationDataset
from ragas.dataset_schema import SingleTurnSample
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.metrics import Faithfulness, ResponseRelevancy

from src.router import route_query

EVAL_SET_PATH = os.path.join(os.path.dirname(__file__), "eval_set.json")
RESULTS_PATH = os.path.join(os.path.dirname(__file__), "ragas_results.json")


def build_samples() -> list[SingleTurnSample]:
    with open(EVAL_SET_PATH) as f:
        eval_set = json.load(f)

    samples = []
    for item in eval_set:
        if item["type"] not in ("rag", "hybrid"):
            continue  # RAGAS metrics here only make sense where retrieval happened

        result = route_query(item["question"])
        contexts = result.get("rag_chunks") or []
        if not contexts:
            print(f"Skipping {item['id']} — no retrieved contexts (likely abstained or SQL-only this run).")
            continue

        samples.append(SingleTurnSample(
            user_input=item["question"],
            response=result["answer"],
            retrieved_contexts=contexts,
        ))
        print(f"Prepared {item['id']}: {len(contexts)} contexts, answer: {result['answer'][:80]}...")

    return samples


if __name__ == "__main__":
    samples = build_samples()
    if not samples:
        print("No eligible rag/hybrid samples with retrieved context — nothing to evaluate.")
        sys.exit(0)

    dataset = EvaluationDataset(samples=samples)

    evaluator_llm = LangchainLLMWrapper(ChatGroq(model="openai/gpt-oss-120b", temperature=0.0))
    evaluator_embeddings = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    )

    print("\nRunning RAGAS evaluation (this calls the LLM multiple times per sample, may take a minute)...")
    result = evaluate(
        dataset=dataset,
        metrics=[Faithfulness(), ResponseRelevancy()],
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
    )

    print("\n=== RAGAS Results ===")
    print(result)

    with open(RESULTS_PATH, "w") as f:
        json.dump(result.to_pandas().to_dict(orient="records"), f, indent=2, default=str)
    print(f"\nDetailed results saved to {RESULTS_PATH}")