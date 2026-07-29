"""
Generates synthetic customers/products/orders/order_items tables and
loads them, along with real EDGAR quarterly_financials data, into a
single SQLite database.

The synthetic order data is scaled so that order_items totals roughly
reconcile with the REAL quarterly revenue pulled by fetch_edgar_data.py
— this is what makes the SQL + RAG demo feel like one coherent dataset
instead of two unrelated data sources.

Usage:
    python scripts/build_synthetic_tables.py --cik 0000320193
"""
import argparse
import json
import os
import random
import sqlite3
from datetime import date

from faker import Faker

fake = Faker()
random.seed(42)
Faker.seed(42)

DB_PATH = "data/db/company.sqlite"

REGIONS = ["North", "South", "East", "West"]
SEGMENTS = ["SMB", "Mid-Market", "Enterprise"]
CATEGORIES = ["Electronics", "Software", "Accessories", "Services"]

N_CUSTOMERS = 200
N_PRODUCTS = 30


def create_schema(conn: sqlite3.Connection) -> None:
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS quarterly_financials (
        quarter TEXT PRIMARY KEY,
        revenue REAL,
        form TEXT,
        accession_number TEXT
    );
    CREATE TABLE IF NOT EXISTS customers (
        customer_id INTEGER PRIMARY KEY,
        name TEXT,
        region TEXT,
        segment TEXT,
        signup_date TEXT
    );
    CREATE TABLE IF NOT EXISTS products (
        product_id INTEGER PRIMARY KEY,
        name TEXT,
        category TEXT,
        unit_price REAL
    );
    CREATE TABLE IF NOT EXISTS orders (
        order_id INTEGER PRIMARY KEY,
        customer_id INTEGER REFERENCES customers(customer_id),
        order_date TEXT,
        status TEXT
    );
    CREATE TABLE IF NOT EXISTS order_items (
        order_item_id INTEGER PRIMARY KEY,
        order_id INTEGER REFERENCES orders(order_id),
        product_id INTEGER REFERENCES products(product_id),
        quantity INTEGER,
        unit_price REAL
    );
    """)


def load_real_financials(conn: sqlite3.Connection, cik: str) -> list[tuple]:
    path = f"data/db/revenues_{cik}.json"
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Run fetch_edgar_data.py and merge_revenue_tags.py first."
        )

    with open(path) as f:
        records = json.load(f)

    rows = [(r["quarter"], r["value"], r["form"], r["accession_number"], r["start"], r["end"]) for r in records]
    conn.executemany(
        "INSERT OR REPLACE INTO quarterly_financials (quarter, revenue, form, accession_number) VALUES (?, ?, ?, ?)",
        [(q, v, f, a) for q, v, f, a, s, e in rows],
    )
    return rows

def generate_customers(conn: sqlite3.Connection) -> None:
    rows = [
        (i, fake.company(), random.choice(REGIONS), random.choice(SEGMENTS),
         fake.date_between("-3y", "-1m").isoformat())
        for i in range(1, N_CUSTOMERS + 1)
    ]
    conn.executemany("INSERT OR REPLACE INTO customers VALUES (?, ?, ?, ?, ?)", rows)


def generate_products(conn: sqlite3.Connection) -> list[tuple]:
    rows = [
        (i, fake.catch_phrase(), random.choice(CATEGORIES), round(random.uniform(20, 500), 2))
        for i in range(1, N_PRODUCTS + 1)
    ]
    conn.executemany("INSERT OR REPLACE INTO products VALUES (?, ?, ?, ?)", rows)
    return rows


def generate_orders_reconciled_to_revenue(conn: sqlite3.Connection, financial_rows: list[tuple], products: list[tuple]) -> None:
    """
    For each real quarter, scales down real revenue to a demo-sized target,
    then generates orders/order_items until their summed value is close to
    that target. Order dates are drawn from within that quarter's ACTUAL
    real start/end date range, so a query filtering by real calendar dates
    correctly finds orders for that period.
    """
    SCALE_FACTOR = 1_000_000

    order_id = 1
    order_item_id = 1

    for quarter, real_revenue, _, _, period_start, period_end in financial_rows:
        target_revenue = real_revenue / SCALE_FACTOR
        running_total = 0.0
        quarter_orders = []
        quarter_items = []

        while running_total < target_revenue * 0.98 and running_total < target_revenue * 1.02:
            customer_id = random.randint(1, N_CUSTOMERS)
            start_date_obj = date.fromisoformat(period_start)
            end_date_obj = date.fromisoformat(period_end)
            order_date = fake.date_between(start_date_obj, end_date_obj).isoformat()
            quarter_orders.append((order_id, customer_id, order_date, "completed"))

            n_items = random.randint(1, 4)
            for _ in range(n_items):
                product = random.choice(products)
                quantity = random.randint(1, 10)
                unit_price = product[3]
                quarter_items.append((order_item_id, order_id, product[0], quantity, unit_price))
                running_total += quantity * unit_price
                order_item_id += 1

            order_id += 1
            if order_id > 50_000:
                break

        conn.executemany("INSERT OR REPLACE INTO orders VALUES (?, ?, ?, ?)", quarter_orders)
        conn.executemany("INSERT OR REPLACE INTO order_items VALUES (?, ?, ?, ?, ?)", quarter_items)
        print(f"{quarter} ({period_start} to {period_end}): real revenue ${real_revenue:,.0f} -> "
              f"scaled target ${target_revenue:,.0f} -> generated ${running_total:,.0f} across {len(quarter_orders)} orders")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cik", required=True)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)

    create_schema(conn)
    financial_rows = load_real_financials(conn, args.cik)
    generate_customers(conn)
    products = generate_products(conn)
    generate_orders_reconciled_to_revenue(conn, financial_rows, products)

    conn.commit()
    conn.close()
    print(f"\nDatabase built at {DB_PATH}")