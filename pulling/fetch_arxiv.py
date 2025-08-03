import feedparser
from datetime import datetime, timedelta, timezone
import pandas as pd
import urllib.parse
import time
import argparse
import os
import json

from utils.utils import saving_to_json_or_csv

ARXIV_API = "https://export.arxiv.org/api/query?"


def is_recent(published_str, days_back=3):
    published_dt = datetime.strptime(published_str, "%Y-%m-%dT%H:%M:%SZ")
    return (datetime.utcnow() - published_dt).days <= days_back


def fetch_arxiv_recent_ai(
    categories=["cs.AI", "cs.LG"], days_back=3,
    max_results=100, retry_sleep=3
):
    """
    Fetch recent AI/ML preprints from arXiv using `submittedDate` filter.
    Returns a DataFrame with columns:
      arxiv_id, title, published, updated, summary, link_abs, link_pdf
    """
    # Compute UTC time range: from X days ago at 00:00 UTC to now
    now_utc = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    start = (now_utc - timedelta(days=days_back)).replace(hour=0, minute=0, second=0, microsecond=0)
    submitted = f"[{start.strftime('%Y%m%d%H%M')}+TO+{now_utc.strftime('%Y%m%d%H%M')}]"

    # start_utc = (now_utc - timedelta(days=days_back)).replace(hour=0, minute=0, second=0, microsecond=0)


    print(f"Submitted date range: {submitted}")

    # Combine categories with OR; URL‑encode later
    cat_query = " OR ".join(f"cat:{c}" for c in categories)
    search_query = f"({cat_query}) AND submittedDate:{submitted}"
    search_query = f"(cat:cs.AI OR cat:cs.LG)"
    # search_query = f"(cat:cs.AI OR cat:cs.LG)"
    

    # Assemble full query with sorting
    params = {
        "search_query": search_query,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
        "start": 0,
        "max_results": max_results,
    }


    query_url = ARXIV_API + urllib.parse.urlencode(params)
    # query_url = "https://export.arxiv.org/api/query?search_query=all:electron&start=0&max_results=1"
    print("Querying:\n", query_url, "\n")

    # Attempt fetching with retry
    for attempt in range(3):
        feed = feedparser.parse(query_url)
        if feed.status != 200:
            print(f"HTTP {feed.status}; retrying in {retry_sleep} sec—attempt {attempt+1}")
            time.sleep(retry_sleep)
        else:
            break
    else:
        raise RuntimeError(f"Failed after 3 attempts: HTTP {feed.status}")

    out = []
    
    print(f"Found {len(feed.entries)} original entries.")
    filtered = [e for e in feed.entries if is_recent(e.published)]
    print(f"Found {len(filtered)} recent entries.")
    for entry in filtered:
        arxiv_id = entry.get('id', '').rsplit('/', 1)[-1]
        links = {lnk.get('title',''): lnk.get('href') for lnk in entry.get('links', [])}
        link_abs = entry.get('id')
        link_pdf = links.get('pdf')
        out.append({
            "arxiv_id": arxiv_id,
            "title": entry.get("title", "").replace("\n", " ").strip(),
            "published": entry.get("published", ""),
            "updated": entry.get("updated", ""),
            "summary": entry.get("summary", "").replace("\n", " ").strip(),
            "link_abs": link_abs,
            "link_pdf": link_pdf
        })

    df = pd.DataFrame(out)
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch recent AI-related arXiv papers.")
    parser.add_argument("--output_path", type=str, default="Data//raw_arxiv_results.json", required=True, help="Path to save the output (JSON or CSV).")
    parser.add_argument("--categories", type=str, nargs="+", default=["cs.AI", "cs.LG"], help="arXiv categories.")
    parser.add_argument("--days_back", type=int, default=3, help="How many days back to include.")
    parser.add_argument("--max_results", type=int, default=100, help="Maximum number of results.")

    args = parser.parse_args()

    df = fetch_arxiv_recent_ai(
        categories=args.categories,
        days_back=args.days_back,
        max_results=args.max_results
    )
    saving_to_json_or_csv(df, args.output_path)
