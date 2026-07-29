"""
Runs the eval set through the full pipeline, checks each result against
its expected behavior, and reports a pass/fail summary.

TODO next: add RAGAS faithfulness/answer-relevancy scoring for "rag" and
"hybrid" items using the retrieved chunks + answer.

Usage:
    python eval/run_eval.py
"""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import json
from dotenv import load_dotenv

load_dotenv()

from src.router import route_query

EVAL_SET_PATH = os.path.join(os.path.dirname(__file__), "eval_set.json")
RESULTS_PATH = os.path.join(os.path.dirname(__file__), "last_run_results.json")


def check_expectation(result: dict, expected: dict) -> tuple[bool, list[str]]:
    """Returns (passed, list_of_failure_reasons)."""
    failures = []

    if result["route"] != expected["route"]:
        failures.append(f"route: expected {expected['route']!r}, got {result['route']!r}")
    if result.get("blocked", False) != expected["blocked"]:
        failures.append(f"blocked: expected {expected['blocked']}, got {result.get('blocked', False)}")
    if result["abstained"] != expected["abstained"]:
        failures.append(f"abstained: expected {expected['abstained']}, got {result['abstained']}")

    expected_contains = expected.get("answer_contains")
    if expected_contains:
        candidates = expected_contains if isinstance(expected_contains, list) else [expected_contains]
        if not any(c.lower() in result["answer"].lower() for c in candidates):
            failures.append(f"answer_contains: expected to find one of {candidates!r} in answer")

    return (len(failures) == 0, failures)


def run() -> None:
    with open(EVAL_SET_PATH) as f:
        eval_set = json.load(f)

    results = []
    n_passed = 0

    for item in eval_set:
        print(f"\n[{item['id']}] ({item['type']}) {item['question']}")
        try:
            result = route_query(item["question"])
            passed, failures = check_expectation(result, item["expected"])
            status = "PASS" if passed else "FAIL"
            print(f"  {status} — route={result['route']} blocked={result.get('blocked')} abstained={result['abstained']}")
            print(f"  -> {result['answer']}")
            if failures:
                for f in failures:
                    print(f"     ✗ {f}")
            if passed:
                n_passed += 1
            results.append({**item, "result": result, "passed": passed, "failures": failures, "error": None})
        except Exception as e:
            print(f"  ERROR: {e}")
            results.append({**item, "result": None, "passed": False, "failures": [str(e)], "error": str(e)})

    print(f"\n{'='*50}")
    print(f"RESULT: {n_passed}/{len(eval_set)} tests passed ({n_passed/len(eval_set)*100:.0f}%)")
    print(f"{'='*50}")

    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Full results saved to {RESULTS_PATH}")


if __name__ == "__main__":
    run()