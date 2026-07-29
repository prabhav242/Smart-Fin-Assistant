"""
SQL agent — converts a natural-language question into SQL, runs it
against the local SQLite database, and returns structured results.
"""
import os
import re
import sqlite3

from src.llm_client import complete

DB_PATH = os.getenv("DB_PATH", "data/db/company.sqlite")

SCHEMA_DESCRIPTION = """
Tables:
- quarterly_financials(quarter TEXT, revenue REAL, form TEXT, accession_number TEXT)
  NOTE: quarter values are formatted like '2026-Q1', '2025-Q4', etc. (YYYY-Qn), not "Q1 2026".
  NOTE: quarterly_financials is NOT related to customers, orders, products, or order_items —
  there is no shared key between them. Never JOIN quarterly_financials with any other table.
- customers(customer_id INTEGER, name TEXT, region TEXT, segment TEXT, signup_date TEXT)
- products(product_id INTEGER, name TEXT, category TEXT, unit_price REAL)
- orders(order_id INTEGER, customer_id INTEGER, order_date TEXT, status TEXT)
  NOTE: order_date is a real calendar date formatted 'YYYY-MM-DD' (e.g. '2025-07-15'),
  NOT a quarter label. To filter orders by calendar quarter, use date ranges, e.g.
  for Q3 2025 (Jul-Sep): order_date >= '2025-07-01' AND order_date <= '2025-09-30'.
- order_items(order_item_id INTEGER, order_id INTEGER, product_id INTEGER,
              quantity INTEGER, unit_price REAL)
  NOTE: both
  """

def generate_sql(question: str) -> str:
    """Prompts the LLM to convert a natural-language question into SQL."""
    prompt = f"""You are a SQL expert. Given the schema below, write ONE SQLite query
that answers the question. Return ONLY the SQL — no explanation, no markdown fences.

{SCHEMA_DESCRIPTION}

Example 1:
Question: What is total revenue by quarter?
SQL: SELECT quarter, revenue FROM quarterly_financials ORDER BY quarter;

Example 2:
Question: Which customer placed the most orders?
SQL: SELECT c.name, COUNT(o.order_id) AS order_count FROM customers c
JOIN orders o ON c.customer_id = o.customer_id
GROUP BY c.customer_id ORDER BY order_count DESC LIMIT 1;
-- Note: always JOIN to customers and select c.name — never return a bare customer_id,
-- since that isn't meaningful to the person asking the question.

Question: {question}
Remember: quarterly_financials has no relationship to any other table — never join it with customers, orders, products, or order_items.
SQL:"""

    raw = complete(prompt)
    cleaned = re.sub(r"```sql|```", "", raw).strip()
    return cleaned


def run_sql_query(question: str) -> dict:
    """Generates SQL for the question, executes it, and returns rows + the query itself."""
    sql = generate_sql(question)
    return {"generated_sql": sql, "columns": None, "rows": None, "_executed": False}


def execute_sql(sql: str) -> dict:
    """Actually runs the SQL — only call this after confirming it's safe."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    try:
        cursor.execute(sql)
        columns = [desc[0] for desc in cursor.description] if cursor.description else []
        rows = cursor.fetchall()
    finally:
        conn.close()
    return {"generated_sql": sql, "columns": columns, "rows": rows, "_executed": True}