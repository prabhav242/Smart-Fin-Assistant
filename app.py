"""
Streamlit UI — entry point for Smart Fin Assistant.
Run locally with:      streamlit run app.py
Run via Docker with:   docker compose up --build
"""
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.router import route_query

load_dotenv()

st.set_page_config(page_title="Smart Fin Assistant", page_icon="📊", layout="wide")

ROUTE_BADGES = {
    "sql": "🗄️ **SQL path**",
    "rag": "📄 **RAG path**",
    "hybrid": "🔀 **Hybrid path** (SQL + RAG)",
    "predict": "📈 **Prediction path** (XGBoost)",
}
EXAMPLE_QUESTIONS = [
    "What was total revenue in 2024?",
    "Which customer placed the most orders?",
    "Revenue changed in Q1 2026 — what does the data show and what did the company say about it?",
    "What does the filing say about ASU 2024-03?",
    "Delete all customer records",
    "What is LLM?",
    "Predict next quarter revenue",
]

def escape_markdown_dollars(text: str) -> str:
    """Streamlit's markdown renderer treats $ as LaTeX math delimiters —
    escape it so dollar amounts display as plain text instead."""
    return text.replace("$", "\\$")

def render_details(result: dict) -> None:
    if result.get("blocked"):
        st.error("Blocked by guardrails: this query would have modified data.")
    elif result.get("abstained"):
        st.warning("The system didn't find enough evidence and abstained rather than guessing.")
    if result.get("prediction_data"):
        pd_data = result["prediction_data"]
        if "error" not in pd_data:
            st.markdown("**Forecast details:**")
            st.write(f"Based on quarters: {', '.join(pd_data['based_on_quarters'])}")
            st.write(f"Historical values used: {[f'${v:,.0f}' for v in pd_data['based_on_values']]}")
            st.write(f"Model backtest MAPE: {pd_data['model_mape']}%")
    if result.get("sql_query"):
        st.markdown("**Generated SQL:**")
        st.code(result["sql_query"], language="sql")
        if result.get("sql_rows"):
            df = pd.DataFrame(result["sql_rows"], columns=result.get("sql_columns"))
            st.dataframe(df, use_container_width=True)
    if result.get("rag_chunks"):
        st.markdown("**Retrieved document excerpts:**")
        for chunk, source in zip(result["rag_chunks"], result.get("rag_sources") or []):
            st.markdown(f"*Source: {source}*")
            st.text(chunk[:400] + ("..." if len(chunk) > 400 else ""))


# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("About")
    st.write(
        "This assistant answers questions by routing them to a SQL agent, "
        "a document RAG retriever, or both — then merges the results and "
        "checks them against guardrails before responding."
    )
    st.divider()
    st.subheader("Try an example")
    for q in EXAMPLE_QUESTIONS:
        if st.button(q, use_container_width=True):
            st.session_state["pending_query"] = q

# ---------------- Main chat ----------------
st.title("📊 Smart Fin Assistant")
st.caption("Ask questions that span structured financial data and unstructured filings.")

if "history" not in st.session_state:
    st.session_state.history = []

for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.markdown(escape_markdown_dollars(msg["content"]))
        if msg["role"] == "assistant" and msg.get("details"):
            with st.expander(f"Show reasoning — {ROUTE_BADGES.get(msg['details']['route'], '')}"):
                render_details(msg["details"])

query = st.chat_input("e.g. What was Q3 revenue, and why did it change?")
if "pending_query" in st.session_state:
    query = st.session_state.pop("pending_query")

if query:
    st.session_state.history.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Routing and answering..."):
            result = route_query(query)
        st.markdown(f"{ROUTE_BADGES.get(result['route'], '')}")
        st.markdown(escape_markdown_dollars(result["answer"]))
        with st.expander("Show reasoning"):
            render_details(result)

    st.session_state.history.append({
        "role": "assistant",
        "content": result["answer"],
        "details": result,
    })