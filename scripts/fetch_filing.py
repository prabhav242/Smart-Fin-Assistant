"""
Downloads the actual filing document (not the XBRL viewer wrapper) directly
from EDGAR's archive, using the company's submissions JSON to find the
correct primary document filename for a given accession number.

Usage:
    python scripts/fetch_filing.py --cik 0000320193 --accession 0000320193-25-000079 --out apple_10k_2025.html
"""
import argparse
import os
import requests

HEADERS = {"User-Agent": "Prabhav prabhavtomar2422003@gmail.com"}
OUTPUT_DIR = "data/documents/raw"


def get_primary_document(cik: str, accession: str) -> str:
    cik_padded = cik.zfill(10)
    url = f"https://data.sec.gov/submissions/CIK{cik_padded}.json"
    data = requests.get(url, headers=HEADERS, timeout=30).json()

    accession_nodash = accession.replace("-", "")
    recent = data["filings"]["recent"]

    for i, acc in enumerate(recent["accessionNumber"]):
        if acc.replace("-", "") == accession_nodash:
            return recent["primaryDocument"][i]

    raise ValueError(f"Accession {accession} not found in recent filings for CIK {cik}")


def download_filing(cik: str, accession: str, out_filename: str) -> None:
    cik_nolead = str(int(cik))
    accession_nodash = accession.replace("-", "")
    primary_doc = get_primary_document(cik, accession)

    doc_url = f"https://www.sec.gov/Archives/edgar/data/{cik_nolead}/{accession_nodash}/{primary_doc}"
    response = requests.get(doc_url, headers=HEADERS, timeout=30)
    response.raise_for_status()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, out_filename)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(response.text)

    print(f"Saved {doc_url} -> {out_path} ({len(response.text):,} characters)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cik", required=True)
    parser.add_argument("--accession", required=True, help="e.g. 0000320193-25-000079")
    parser.add_argument("--out", required=True, help="output filename, e.g. apple_10k_2025.html")
    args = parser.parse_args()

    download_filing(args.cik, args.accession, args.out)