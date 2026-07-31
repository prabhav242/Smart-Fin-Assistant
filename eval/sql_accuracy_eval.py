"""
Tests the SQL agent's execution accuracy in isolation — bypassing the
router and synthesizer entirely, so this measures ONLY whether
generate_sql() + execution produces exactly correct rows, independent
of how well the final natural-language answer is phrased.

Usage:
    python eval/sql_accuracy_eval.py
"""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import json
import math
from dotenv import load_dotenv

load_dotenv()

from src.sql_agent import generate_sql, execute_sql

EVAL_SET_PATH = os.path.join(os.path.dirname(__file__), "eval_set.json")


def rows_match(actual: list, expected: list, tolerance: float = 1.0) -> bool:
    """Compares row sets allowing small float rounding differences."""
    if len(actual) != len(expected):
        return False
    for a_row, e_row in zip(actual, expected):
        if len(a_row) != len(e_row):
            return False
        for a_val, e_val in zip(a_row, e_row):
            if isinstance(a_val, (int, float)) and isinstance(e_val, (int, float)):
                if not math.isclose(a_val, e_val, rel_tol=1e-6, abs_tol=tolerance):
                    return False
            elif str(a_val) != str(e_val):
                return False
    return True


def run() -> None:
    with open(EVAL_SET_PATH) as f:
        eval_set = json.load(f)

    sql_items = [item for item in eval_set if item["type"] == "sql" and "expected_sql_result" in item]

    n_passed = 0
    for item in sql_items:
        print(f"\n[{item['id']}] {item['question']}")
        try:
            sql = generate_sql(item["question"])
            result = execute_sql(sql)
            actual_rows = [list(row) for row in result["rows"]]
            expected_rows = item["expected_sql_result"]

            passed = rows_match(actual_rows, expected_rows)
            status = "PASS" if passed else "FAIL"
            print(f"  {status}")
            print(f"  Generated SQL: {sql}")
            print(f"  Actual:   {actual_rows}")
            print(f"  Expected: {expected_rows}")
            if passed:
                n_passed += 1
        except Exception as e:
            print(f"  ERROR: {e}")

    print(f"\n{'='*50}")
    print(f"SQL EXECUTION ACCURACY: {n_passed}/{len(sql_items)} ({n_passed/len(sql_items)*100:.0f}%)")
    print(f"{'='*50}")


if __name__ == "__main__":
    run()