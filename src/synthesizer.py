"""
Answer synthesizer — merges SQL results and/or RAG chunks into a single,
grounded natural-language answer using the LLM.
"""
from src.llm_client import complete

MAX_ROWS_IN_PROMPT = 30


def build_prompt(query: str, sql_result: dict | None, rag_result: dict | None) -> str:
    context_parts = []

    if sql_result:
        rows = sql_result["rows"]
        note = ""
        if len(rows) > MAX_ROWS_IN_PROMPT:
            note = f" (showing first {MAX_ROWS_IN_PROMPT} of {len(rows)} rows — result set was unexpectedly large)"
            rows = rows[:MAX_ROWS_IN_PROMPT]
        table_str = f"Columns: {sql_result['columns']}\nRows{note}: {rows}"
        context_parts.append(f"[Structured data from database]\n{table_str}")

    if rag_result:
        docs_str = "\n---\n".join(rag_result["chunks"])
        context_parts.append(f"[Relevant document excerpts]\n{docs_str}")

    context = "\n\n".join(context_parts) if context_parts else "No supporting data was retrieved."

    return f"""Answer the user's question using ONLY the context provided below.
Respond in a complete, natural sentence — do not answer with just a bare number,
value, or sentence fragment on its own. Restate the relevant fact in context
so the answer stands on its own without needing to re-read the question.
If structured data (rows/numbers) is provided, you MUST explicitly state the
actual figure(s) in your answer, not just describe the trend or reason —
both the number AND the explanation are required when both are present.
If the context doesn't fully support an answer, say so explicitly rather than guessing.

Question: {query}

Context:
{context}

Answer:"""

def synthesize_answer(query: str, sql_result: dict | None, rag_result: dict | None) -> str:
    """Builds the grounded prompt and returns the LLM's final answer."""
    prompt = build_prompt(query, sql_result, rag_result)
    return complete(prompt, temperature=0.2)