"""
Pulls real quarterly financial data from SEC EDGAR's XBRL API for a
given company, and saves it as a JSON file ready to load into SQLite.

Usage:
    python scripts/fetch_edgar_data.py --cik 0000320193 --concept Revenues

Notes:
- No API key needed, but SEC requires a descriptive User-Agent header.
- CIKs can be looked up at https://www.sec.gov/cgi-bin/browse-edgar
"""
import argparse
import json
import os
import requests
from datetime import date,timedelta

HEADERS = {"User-Agent": "Prabhav prabhavtomar2422003@gmail.com"}
OUTPUT_DIR = "data/db"


def fetch_company_concept(cik: str, concept: str, taxonomy: str = "us-gaap") -> dict:
    cik_padded = cik.zfill(10)
    url = f"https://data.sec.gov/api/xbrl/companyconcept/CIK{cik_padded}/{taxonomy}/{concept}.json"
    response = requests.get(url, headers=HEADERS, timeout=30)
    response.raise_for_status()
    return response.json()


def extract_quarterly_values(data: dict) -> list[dict]:
    """
    Filters to genuinely quarterly (~90-day) periods only, excluding
    annual totals that get mixed in from comparative-period tagging.
    Labels each entry using its actual end date, not the filer's
    self-reported fy/fp (which can be unreliable/inconsistent).
    """
    records = []
    seen_periods = set()

    for entry in data.get("units", {}).get("USD", []):
        if entry.get("form") not in ("10-Q", "10-K"):
            continue
        if not entry.get("start") or not entry.get("end"):
            continue

        start = date.fromisoformat(entry["start"])
        end = date.fromisoformat(entry["end"])
        duration_days = (end - start).days
        

        if not (80 <= duration_days <= 100):  # keep quarterly spans only
            continue

        midpoint = start + (end - start) / 2

        period_key = (entry["start"], entry["end"])
        if period_key in seen_periods:  # de-dupe repeated comparative tags
            continue
        seen_periods.add(period_key)

        records.append({
            "quarter": f"{midpoint.year}-Q{(midpoint.month - 1) // 3 + 1}",
            "value": entry["val"],
            "start": entry["start"],
            "end": entry["end"],
            "form": entry["form"],
            "accession_number": entry["accn"],
        })

    records.sort(key=lambda r: r["end"])
    return records

def extract_annual_values(data: dict) -> list[dict]:
    """
    Extracts full fiscal-year (~365-day) periods only. These are needed
    to derive the one quarter per year that 10-Ks don't separately tag
    (see module docstring in derive_missing_quarters.py for why).
    """
    records = []
    seen_periods = set()

    for entry in data.get("units", {}).get("USD", []):
        if entry.get("form") not in ("10-K",):
            continue
        if not entry.get("start") or not entry.get("end"):
            continue

        start = date.fromisoformat(entry["start"])
        end = date.fromisoformat(entry["end"])
        duration_days = (end - start).days

        if not (350 <= duration_days <= 380):  # full fiscal year only
            continue

        period_key = (entry["start"], entry["end"])
        if period_key in seen_periods:
            continue
        seen_periods.add(period_key)

        records.append({
            "fiscal_year_end": entry["end"],
            "value": entry["val"],
            "start": entry["start"],
            "end": entry["end"],
            "form": entry["form"],
            "accession_number": entry["accn"],
        })

    records.sort(key=lambda r: r["end"])
    return records

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cik", required=True, help="Company CIK, e.g. 0000320193 for Apple")
    parser.add_argument("--concept", default="Revenues", help="XBRL concept, e.g. Revenues, NetIncomeLoss")
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    raw = fetch_company_concept(args.cik, args.concept)

    quarterly = extract_quarterly_values(raw)
    out_path = os.path.join(OUTPUT_DIR, f"{args.concept.lower()}_{args.cik}.json")
    with open(out_path, "w") as f:
        json.dump(quarterly, f, indent=2)
    print(f"Saved {len(quarterly)} quarterly records to {out_path}")

    annual = extract_annual_values(raw)
    annual_out_path = os.path.join(OUTPUT_DIR, f"{args.concept.lower()}_annual_{args.cik}.json")
    with open(annual_out_path, "w") as f:
        json.dump(annual, f, indent=2)
    print(f"Saved {len(annual)} annual records to {annual_out_path}")