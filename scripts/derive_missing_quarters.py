"""
Derives the one quarter per fiscal year that 10-K filings don't
separately tag. Annual filings report the full fiscal year total and
three of the four quarters (via referenced 10-Qs), but the final
quarter is only ever implied — computed as:

    missing_quarter = fiscal_year_total - sum(the other three quarters)

This is a genuine, well-known EDGAR/XBRL quirk, not a bug in our
extraction — the data simply isn't reported as a standalone period.

Usage:
    python scripts/derive_missing_quarters.py --cik 0000320193
"""
import argparse
import json
import os
from datetime import date, timedelta

OLD_TAG = "revenues"
NEW_TAG = "revenuefromcontractwithcustomerexcludingassessedtax"
OUTPUT_DIR = "data/db"
TOLERANCE = timedelta(days=5)


def load_json(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return json.load(f)


def merge_annual(cik: str) -> list[dict]:
    """Same merge logic as merge_revenue_tags.py, applied to annual data."""
    old = load_json(os.path.join(OUTPUT_DIR, f"{OLD_TAG}_annual_{cik}.json"))
    new = load_json(os.path.join(OUTPUT_DIR, f"{NEW_TAG}_annual_{cik}.json"))

    merged = {r["end"]: r for r in old}
    for r in new:
        merged[r["end"]] = r  # newer tag wins on overlapping fiscal years
    return sorted(merged.values(), key=lambda r: r["end"])


def find_gap(fy_start: date, fy_end: date, covered_periods: list[tuple]) -> tuple | None:
    """Finds the one uncovered date range within a fiscal year, if any."""
    covered = sorted(covered_periods, key=lambda p: p[0])
    pointer = fy_start
    gaps = []

    for start, end in covered:
        if start > pointer + TOLERANCE:
            gaps.append((pointer, start))
        pointer = max(pointer, end)

    if fy_end > pointer + TOLERANCE:
        gaps.append((pointer, fy_end))

    # We expect exactly one ~90-day gap (the missing quarter). If we see
    # something else, this fiscal year is too messy to safely derive —
    # skip it rather than guess.
    valid_gaps = [g for g in gaps if 80 <= (g[1] - g[0]).days <= 100]
    return valid_gaps[0] if len(valid_gaps) == 1 else None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cik", required=True)
    args = parser.parse_args()

    quarterly_path = os.path.join(OUTPUT_DIR, f"revenues_{args.cik}.json")
    quarterly_records = load_json(quarterly_path)
    annual_records = merge_annual(args.cik)

    derived_count = 0

    for fy in annual_records:
        fy_start = date.fromisoformat(fy["start"])
        fy_end = date.fromisoformat(fy["end"])

        # Quarters already in our data that fall within this fiscal year
        in_range = [
            r for r in quarterly_records
            if date.fromisoformat(r["start"]) >= fy_start - TOLERANCE
            and date.fromisoformat(r["end"]) <= fy_end + TOLERANCE
        ]

        if len(in_range) != 3:
            continue  # either already complete, or too incomplete to safely derive

        gap = find_gap(fy_start, fy_end, [(date.fromisoformat(r["start"]), date.fromisoformat(r["end"])) for r in in_range])
        if gap is None:
            continue

        gap_start, gap_end = gap
        missing_value = fy["value"] - sum(r["value"] for r in in_range)
        midpoint = gap_start + (gap_end - gap_start) / 2

        derived_record = {
            "quarter": f"{midpoint.year}-Q{(midpoint.month - 1) // 3 + 1}",
            "value": missing_value,
            "start": gap_start.isoformat(),
            "end": gap_end.isoformat(),
            "form": "derived",
            "accession_number": fy["accession_number"],
        }

        # Avoid clobbering an existing quarter with the same label
        if not any(r["quarter"] == derived_record["quarter"] for r in quarterly_records):
            quarterly_records.append(derived_record)
            derived_count += 1
            print(f"Derived {derived_record['quarter']}: "
                  f"FY total ${fy['value']:,.0f} - three known quarters = ${missing_value:,.0f}")

    quarterly_records.sort(key=lambda r: r["quarter"])
    with open(quarterly_path, "w") as f:
        json.dump(quarterly_records, f, indent=2)

    print(f"\nDerived {derived_count} missing quarters. "
          f"Total quarters now: {len(quarterly_records)} -> {quarterly_path}")