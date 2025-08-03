import os
import time
import argparse
import requests
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from utils.utils import saving_to_json_or_csv

# Load Semantic Scholar API key from .env
load_dotenv()
S2_API_KEY = os.getenv("S2_API_KEY")
S2_BASE = "https://api.semanticscholar.org/graph/v1"
HEADERS = {"x-api-key": S2_API_KEY}

# Fields to fetch
PAPER_FIELDS = "title,year,venue,fieldsOfStudy,citationCount,referenceCount,authors"
AUTHOR_FIELDS = "name,hIndex,citationCount,paperCount"


def normalize_arxiv_id(arxiv_url_or_id: str) -> str:
    return arxiv_url_or_id.strip().split("/")[-1].replace("arXiv:", "")


def lookup_paper_s2(arxiv_id=None, title=None):
    if arxiv_id:
        url = f"{S2_BASE}/paper/ARXIV:{arxiv_id[:-2]}"
        params = {"fields": PAPER_FIELDS}
        r = requests.get(url, headers=HEADERS, params=params)
        if r.status_code == 200:
            return r.json()

    if title:
        url = f"{S2_BASE}/paper/search"
        params = {"query": title, "limit": 1, "fields": PAPER_FIELDS}
        r = requests.get(url, headers=HEADERS, params=params)
        if r.status_code == 200 and r.json()["data"]:
            return r.json()["data"][0]

    return None


def enrich_author_profiles_s2(authors: list):
    enriched = []
    for a in authors:
        author_id = a.get("authorId")
        if not author_id:
            continue
        url = f"{S2_BASE}/author/{author_id}"
        params = {"fields": AUTHOR_FIELDS}
        r = requests.get(url, headers=HEADERS, params=params)
        if r.status_code == 200:
            enriched.append(r.json())
        time.sleep(0.5)
    return enriched


def enrich_paper_with_s2(row):
    paper = None
    if "arxiv_id" in row and row["arxiv_id"]:
        paper = lookup_paper_s2(arxiv_id=row["arxiv_id"])
    elif "title" in row:
        paper = lookup_paper_s2(title=row["title"])

    if not paper:
        return {
            "paper_citation_count": None,
            "paper_reference_count": None,
            "s2_venue": None,
            "s2_year": None,
            "s2_fields": None,
            "s2_authors": [],
            "s2_author_profiles": [],
        }

    enriched_authors = enrich_author_profiles_s2(paper.get("authors", []))

    return {
        "paper_citation_count": paper.get("citationCount"),
        "paper_reference_count": paper.get("referenceCount"),
        "s2_venue": paper.get("venue"),
        "s2_year": paper.get("year"),
        "s2_fields": paper.get("fieldsOfStudy"),
        "s2_authors": paper.get("authors"),
        "s2_author_profiles": enriched_authors,
    }


def batch_enrich_dataframe(df, delay=1.0):
    enriched_rows = []
    for _, row in tqdm(df.iterrows(), total=len(df)):
        enriched = enrich_paper_with_s2(row)
        enriched_rows.append(enriched)
        time.sleep(delay)

    for key in enriched_rows[0].keys():
        df[key] = [e[key] for e in enriched_rows]
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Enrich arXiv papers with Semantic Scholar metadata.")
    parser.add_argument("--input_path", type=str, required=True, help="Input JSON path.")
    parser.add_argument("--output_path", type=str, required=True, help="Output enriched JSON path.")
    parser.add_argument("--delay", type=float, default=1.0, help="Request delay in seconds.")

    args = parser.parse_args()

    df_input = pd.read_json(args.input_path)
    df_enriched = batch_enrich_dataframe(df_input, delay=args.delay)
    saving_to_json_or_csv(df_enriched, args.output_path)
