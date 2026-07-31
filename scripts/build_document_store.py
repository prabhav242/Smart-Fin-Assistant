"""
Cleans raw EDGAR 10-K/10-Q HTML filings down to their MD&A section,
chunks the text, and ingests it into the Chroma vector store.

Real filings mention "Item 7 / Management's Discussion and Analysis"
multiple times — once in the Table of Contents, sometimes in
cross-references — before the actual section itself. We take the LAST
match in the document, since the real section reliably comes after all
ToC/reference mentions.

Usage:
    python scripts/build_document_store.py
"""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import re
import glob

from bs4 import BeautifulSoup

from src.rag_pipeline import ingest_documents

RAW_DIR = "data/documents/raw"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

MDA_START_PATTERN = re.compile(r"item\s+7\.?\s+management.?s discussion", re.IGNORECASE)
MDA_END_PATTERN = re.compile(r"item\s+7a\.?\s+quantitative", re.IGNORECASE)

# 10-Qs use "Item 2" instead of "Item 7" for the same MD&A section
MDA_START_PATTERN_10Q = re.compile(r"item\s+2\.?\s+management.?s discussion", re.IGNORECASE)
MDA_END_PATTERN_10Q = re.compile(r"item\s+3\.?\s+quantitative", re.IGNORECASE)


def strip_html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "table"]):
        tag.decompose()
    return soup.get_text(separator="\n")

RISK_START_PATTERN = re.compile(r"item\s+1a\.?\s+risk factors", re.IGNORECASE)
RISK_END_PATTERN = re.compile(r"item\s+1b\.?\s+unresolved staff comments|item\s+2\.?\s+properties", re.IGNORECASE)


def extract_risk_factors_section(text: str) -> str:
    start_matches = list(RISK_START_PATTERN.finditer(text))
    if not start_matches:
        print("  WARNING: could not find Risk Factors start marker.")
        return ""
    start = start_matches[-1].start()  # last match, same ToC-avoidance logic as MD&A

    end_matches = list(RISK_END_PATTERN.finditer(text))
    end_matches_after_start = [m for m in end_matches if m.start() > start]
    end = end_matches_after_start[0].start() if end_matches_after_start else min(start + 40000, len(text))

    return text[start:end].strip()

def extract_mda_section(text: str, is_10q: bool = False) -> str:
    start_pattern = MDA_START_PATTERN_10Q if is_10q else MDA_START_PATTERN
    end_pattern = MDA_END_PATTERN_10Q if is_10q else MDA_END_PATTERN

    start_matches = list(start_pattern.finditer(text))
    if not start_matches:
        print("  WARNING: could not find MD&A start marker — check this filing's formatting.")
        return ""

    # Take the LAST match — earlier ones are Table of Contents / cross-references
    start = start_matches[-1].start()

    end_matches = list(end_pattern.finditer(text))
    end_matches_after_start = [m for m in end_matches if m.start() > start]
    end = end_matches_after_start[0].start() if end_matches_after_start else min(start + 40000, len(text))

    return text[start:end].strip()


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return [c.strip() for c in chunks if len(c.strip()) > 50]


if __name__ == "__main__":
    all_chunks, all_metadatas = [], []

    filing_paths = glob.glob(os.path.join(RAW_DIR, "*.html"))
    if not filing_paths:
        print(f"No .html filings found in {RAW_DIR}.")

    for path in filing_paths:
        filename = os.path.basename(path)
        is_10q = "10q" in filename.lower()
        print(f"Processing {filename} (treating as {'10-Q' if is_10q else '10-K'})...")

        with open(path, encoding="utf-8") as f:
            html = f.read()

        text = strip_html_to_text(html)
        sections_to_process = [("MD&A", extract_mda_section(text, is_10q=is_10q))]
        if not is_10q:
            sections_to_process.append(("Risk Factors", extract_risk_factors_section(text)))

        for section_name, section_text in sections_to_process:
            if not section_text:
                continue
            chunks = chunk_text(section_text)
            for chunk in chunks:
                all_chunks.append(chunk)
                all_metadatas.append({"source_file": filename, "section": section_name})
            print(f"  -> {section_name}: {len(chunks)} chunks, {len(section_text)} characters")

    if all_chunks:
        ingest_documents(all_chunks, all_metadatas)
        print(f"\nIngested {len(all_chunks)} total chunks into the vector store.")