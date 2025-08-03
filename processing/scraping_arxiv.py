import time
import argparse
import pandas as pd
import requests
from tqdm import tqdm
from bs4 import BeautifulSoup
from utils.utils import saving_to_json_or_csv  # ✅ use your existing saving function


def scrape_arxiv_details(url: str, delay=1.0) -> dict:
    """
    Fetches author list, primary category, DOI (if present), and abstract
    from an arXiv abstract page.
    """
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        resp = requests.get(url, headers=headers)
        resp.raise_for_status()
    except Exception as e:
        print(f"[Error fetching {url}]: {e}")
        return {}

    soup = BeautifulSoup(resp.text, "html.parser")

    # 🔸 Authors
    authors = []
    for a in soup.select("div.authors a"):
        authors.append(a.get_text().strip())

    # 🔸 Categories
    cat_elem = soup.find("span", class_="primary-subject")
    primary_category = cat_elem.get_text().strip() if cat_elem else None

    # 🔸 DOI (if journal/publication DOI listed)
    doi = None
    doi_tag = soup.find("a", href=lambda val: val and "doi.org" in val)
    if doi_tag:
        doi = doi_tag['href'].strip()

    # 🔸 Abstract (sometimes split under blockquote > span.abstract-full)
    abs_elem = soup.find("blockquote", class_="abstract")
    if abs_elem:
        # strip leading "Abstract: " label
        abstract = abs_elem.get_text().replace("Abstract:", "").strip()
    else:
        abstract = None

    return {
        "authors": authors,
        "primary_category": primary_category,
        "doi": doi,
        "abstract": abstract
    }


def scrape_arxiv_dataframe(df: pd.DataFrame, delay: float = 1.0) -> pd.DataFrame:
    """
    Applies arXiv HTML scraping to a DataFrame of raw arXiv entries.
    """
    enriched = []
    for _, row in tqdm(df.iterrows(), total=len(df)):
        info = scrape_arxiv_details(row["link_abs"], delay=delay)
        enriched.append({**row, **info})
    return pd.DataFrame(enriched)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scrape metadata from arXiv abstract pages.")
    parser.add_argument("--input_path", type=str, required=True, help="Path to raw arXiv JSON file.")
    parser.add_argument("--output_path", type=str, required=True, help="Path to save enriched JSON file.")
    parser.add_argument("--delay", type=float, default=1.0, help="Delay between requests (in seconds).")

    args = parser.parse_args()

    df_raw = pd.read_json(args.input_path)
    df_enriched = scrape_arxiv_dataframe(df_raw, delay=args.delay)
    saving_to_json_or_csv(df_enriched, args.output_path)
