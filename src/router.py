"""
Router — implemented as a LangGraph StateGraph. Each node wraps an
already-tested function (SQL agent, corrective RAG, guardrails,
synthesizer); this file only defines the graph structure connecting them.

Flow:
  classify -> (sql/hybrid) generate_sql -> [safety check] -> execute_sql -> (hybrid) retrieve_rag -> check_abstain -> synthesize
            -> (rag)     retrieve_rag ------------------------------------------------------------> check_abstain -> synthesize
"""
from typing import TypedDict, Optional

from langgraph.graph import StateGraph, END

from src.sql_agent import run_sql_query, execute_sql
from src.rag_pipeline import retrieve_context_corrective
from src.synthesizer import synthesize_answer
from src.guardrails import is_safe_sql, should_abstain
from src.predictor_agent import predict_next_quarter_revenue, extract_requested_quarter
from src.predictor_agent import predict_next_quarter_revenue

class GraphState(TypedDict, total=False):
    query: str
    route: str
    sql_gen: Optional[dict]
    sql_result: Optional[dict]
    rag_result: Optional[dict]
    should_abstain: bool
    result: dict


def classify_query(query: str) -> str:
    """
    TODO: replace this naive keyword heuristic with an LLM call that
    classifies intent more reliably.
    """
    query_lower = query.lower()
    numeric_signals = ["revenue", "total", "how many", "average", "sales",
                        "quarter", "count", "customers", "orders", "products"]
    narrative_signals = ["why", "explain", "what did", "reason", "risk", "outlook", "say about",
                          "happening", "going on", "at the time", "back then", "context"]
    destructive_signals = ["delete", "drop", "update", "remove", "insert", "modify"]
    predict_signals = ["predict", "forecast", "next quarter", "future revenue", "will revenue",
                    "expected revenue", "what will", "going to be", "estimate"]

    has_numeric = any(w in query_lower for w in numeric_signals)
    has_narrative = any(w in query_lower for w in narrative_signals)
    has_destructive = any(w in query_lower for w in destructive_signals)
    has_predict = any(w in query_lower for w in predict_signals)

    if has_destructive:
        return "sql"
    if has_predict:
        return "predict"
    if has_numeric and has_narrative:
        return "hybrid"
    if has_numeric:
        return "sql"
    return "rag"


# ---------------- Nodes ----------------

def node_classify(state: GraphState) -> dict:
    return {"route": classify_query(state["query"])}

def node_predict(state: GraphState) -> dict:
    prediction = predict_next_quarter_revenue()
    if "error" in prediction:
        answer = prediction["error"]
    else:
        requested_quarter = extract_requested_quarter(state["query"])
        predicted_quarter = prediction["predicted_quarter"]

        forecast_sentence = (
            f"the model predicts {predicted_quarter} revenue will be approximately "
            f"${prediction['predicted_revenue']:,.0f}, with historical accuracy suggesting "
            f"the actual figure could reasonably fall between "
            f"${prediction['predicted_range_low']:,.0f} and ${prediction['predicted_range_high']:,.0f}."
        )

        if requested_quarter and requested_quarter != predicted_quarter:
            answer = (
                f"This model currently only forecasts one quarter ahead ({predicted_quarter}), "
                f"so it can't directly predict {requested_quarter}. As the closest available forecast, "
                f"{forecast_sentence}"
            )
        else:
            answer = f"Based on the most recent real data, {forecast_sentence}"

    return {"result": {
        "answer": answer,
        "route": "predict", "abstained": False, "blocked": False,
        "sql_query": None, "sql_columns": None, "sql_rows": None,
        "rag_chunks": None, "rag_sources": None,
        "prediction_data": prediction,
    }}


def node_generate_sql(state: GraphState) -> dict:
    return {"sql_gen": run_sql_query(state["query"])}


def node_execute_sql(state: GraphState) -> dict:
    return {"sql_result": execute_sql(state["sql_gen"]["generated_sql"])}


def node_retrieve_rag(state: GraphState) -> dict:
    return {"rag_result": retrieve_context_corrective(state["query"])}


def node_check_abstain(state: GraphState) -> dict:
    return {"should_abstain": should_abstain(state.get("sql_result"), state.get("rag_result"))}


def node_blocked(state: GraphState) -> dict:
    return {"result": {
        "answer": "I can't run that query — it looks like it would modify data, which isn't permitted.",
        "route": state["route"], "abstained": False, "blocked": True,
        "sql_query": state["sql_gen"].get("generated_sql"),
        "sql_columns": None, "sql_rows": None,
        "rag_chunks": None, "rag_sources": None,
    }}


def node_abstained(state: GraphState) -> dict:
    sql_result, rag_result = state.get("sql_result"), state.get("rag_result")
    sql_gen = state.get("sql_gen") or {}
    return {"result": {
        "answer": "Not enough evidence to answer this question.",
        "route": state["route"], "abstained": True, "blocked": False,
        "sql_query": sql_result.get("generated_sql") if sql_result else sql_gen.get("generated_sql"),
        "sql_columns": sql_result.get("columns") if sql_result else None,
        "sql_rows": sql_result.get("rows") if sql_result else None,
        "rag_chunks": rag_result.get("chunks") if rag_result else None,
        "rag_sources": [m.get("source_file") for m in rag_result.get("metadatas", [])] if rag_result else None,
    }}


def node_synthesize(state: GraphState) -> dict:
    sql_result, rag_result = state.get("sql_result"), state.get("rag_result")
    answer = synthesize_answer(state["query"], sql_result, rag_result)
    return {"result": {
        "answer": answer,
        "route": state["route"], "abstained": False, "blocked": False,
        "sql_query": sql_result.get("generated_sql") if sql_result else None,
        "sql_columns": sql_result.get("columns") if sql_result else None,
        "sql_rows": sql_result.get("rows") if sql_result else None,
        "rag_chunks": rag_result.get("chunks") if rag_result else None,
        "rag_sources": [m.get("source_file") for m in rag_result.get("metadatas", [])] if rag_result else None,
    }}


# ---------------- Conditional edges ----------------

def route_after_classify(state: GraphState) -> str:
    if state["route"] == "predict":
        return "predict"
    return "retrieve_rag" if state["route"] == "rag" else "generate_sql"


def route_after_generate_sql(state: GraphState) -> str:
    return "blocked" if not is_safe_sql(state["sql_gen"]["generated_sql"]) else "execute_sql"


def route_after_execute_sql(state: GraphState) -> str:
    return "retrieve_rag" if state["route"] == "hybrid" else "check_abstain"


def route_after_abstain_check(state: GraphState) -> str:
    return "abstained" if state["should_abstain"] else "synthesize"


# ---------------- Build graph ----------------

builder = StateGraph(GraphState)
builder.add_node("classify", node_classify)
builder.add_node("predict", node_predict)
builder.add_node("generate_sql", node_generate_sql)
builder.add_node("execute_sql", node_execute_sql)
builder.add_node("retrieve_rag", node_retrieve_rag)
builder.add_node("check_abstain", node_check_abstain)
builder.add_node("blocked", node_blocked)
builder.add_node("abstained", node_abstained)
builder.add_node("synthesize", node_synthesize)

builder.set_entry_point("classify")
builder.add_conditional_edges("classify", route_after_classify,
                               {"predict": "predict", "retrieve_rag": "retrieve_rag", "generate_sql": "generate_sql"})
builder.add_edge("predict", END)
builder.add_conditional_edges("generate_sql", route_after_generate_sql,
                               {"blocked": "blocked", "execute_sql": "execute_sql"})
builder.add_conditional_edges("execute_sql", route_after_execute_sql,
                               {"retrieve_rag": "retrieve_rag", "check_abstain": "check_abstain"})
builder.add_edge("retrieve_rag", "check_abstain")
builder.add_conditional_edges("check_abstain", route_after_abstain_check,
                               {"abstained": "abstained", "synthesize": "synthesize"})
builder.add_edge("blocked", END)
builder.add_edge("abstained", END)
builder.add_edge("synthesize", END)

graph = builder.compile()


def route_query(query: str) -> dict:
    """Entry point — same external interface as before, so app.py needs no changes."""
    final_state = graph.invoke({"query": query})
    return final_state["result"]