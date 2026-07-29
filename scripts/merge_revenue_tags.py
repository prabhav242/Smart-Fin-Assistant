"""
Merges two XBRL tag pulls (old 'Revenues' tag + newer 'RevenueFromContract...'
tag) into a single, continuous, de-duplicated quarterly revenue series.

Companies changed which tag they use for revenue around 2018 (following the
ASC 606 accounting standard change), so a single-tag pull often has a gap
or an early cutoff. This script combines both, preferring the newer tag's
value whenever a quarter appears in both (since it reflects the current
accounting standard).

Usage:
    python scripts/merge_revenue_tags.py --cik 0000320193
"""
import argparse
import json
import os

OLD_TAG = "revenues"
NEW_TAG = "revenuefromcontractwithcustomerexcludingassessedtax"
OUTPUT_DIR = "data/db"


def load_records(cik: str, tag: str) -> list[dict]:
    path = os.path.join(OUTPUT_DIR, f"{tag}_{cik}.json")
    if not os.path.exists(path):
        print(f"Warning: {path} not found, skipping.")
        return []
    with open(path) as f:
        return json.load(f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cik", required=True)
    args = parser.parse_args()

    old_records = load_records(args.cik, OLD_TAG)
    new_records = load_records(args.cik, NEW_TAG)

    merged = {r["quarter"]: r for r in old_records}
    for r in new_records:
        merged[r["quarter"]] = r  # newer tag overwrites old tag for overlapping quarters

    final_records = sorted(merged.values(), key=lambda r: r["quarter"])

    out_path = os.path.join(OUTPUT_DIR, f"revenues_{args.cik}.json")
    with open(out_path, "w") as f:
        json.dump(final_records, f, indent=2)

    print(f"Merged {len(old_records)} old-tag + {len(new_records)} new-tag records "
          f"into {len(final_records)} unique quarters -> {out_path}")