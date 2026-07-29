"""
Guardrails — safety checks that run before executing SQL and before
returning an answer to the user.
"""

DESTRUCTIVE_KEYWORDS = ["DROP", "DELETE", "UPDATE", "INSERT", "ALTER", "TRUNCATE"]


def is_safe_sql(sql: str) -> bool:
    """Rejects any generated SQL that would modify data. Read-only queries only."""
    sql_upper = sql.upper()
    return not any(keyword in sql_upper for keyword in DESTRUCTIVE_KEYWORDS)


def should_abstain(sql_result: dict | None, rag_result: dict | None) -> bool:
    """
    Decides whether the system has enough evidence to answer at all.

    For the RAG side, this relies on retrieve_context_corrective() having
    already graded and filtered chunks for relevance — an empty chunk
    list here means corrective retries were exhausted with nothing
    relevant found, not just "vector search returned zero results."
    """
    no_sql_evidence = sql_result is not None and len(sql_result.get("rows", [])) == 0
    no_rag_evidence = rag_result is not None and len(rag_result.get("chunks", [])) == 0

    both_present = sql_result is not None and rag_result is not None
    only_sql = sql_result is not None and rag_result is None
    only_rag = rag_result is not None and sql_result is None
    neither = sql_result is None and rag_result is None

    if neither:
        return True
    if only_sql and no_sql_evidence:
        return True
    if only_rag and no_rag_evidence:
        return True
    if both_present and no_sql_evidence and no_rag_evidence:
        return True
    return False