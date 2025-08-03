import os
import time
import argparse
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from typing import Callable

from pulling.fetch_arxiv import fetch_arxiv_recent_ai
from processing.scraping_arxiv import scrape_arxiv_dataframe
from processing.enrich_semanticscholar import batch_enrich_dataframe
from processing.author_score import apply_author_authority_score
from summarization.summarize import summarize_paper_qwen
from ranking.rank import rank_papers
from utils.utils import saving_to_json_or_csv, pretty_print_papers_wrap

def run_pipeline(
    output_dir: str = "Data",
    categories: list[str] = ["cs.AI", "cs.LG"],
    days_back: int = 3,
    max_results: int = 50,
    s2_delay: float = 1.0,
    arxiv_delay: float = 1.0,
    summary_model: str = "qwen-turbo",
    ranking_strategy: str = "published_time",
    top_k: int = 10,
    do_summary: bool = False,
    log_callback: Callable[[str], None] = print
):
    os.makedirs(output_dir, exist_ok=True)
    today = time.strftime("%m%d")

    # Step 1: Pull from arXiv
    log_callback("\n🔍 Pulling from arXiv...")
    df = fetch_arxiv_recent_ai(categories=categories, days_back=days_back, max_results=max_results)
    raw_path = f"{output_dir}/raw_arxiv_results_{today}.json"
    saving_to_json_or_csv(df, raw_path)

    # Step 2: Scrape arXiv pages
    log_callback("\n🌐 Scraping arXiv details...")
    df_scraped = scrape_arxiv_dataframe(df, delay=arxiv_delay)
    scraped_path = f"{output_dir}/scraped_arxiv_results_{today}.json"
    saving_to_json_or_csv(df_scraped, scraped_path)

    # Step 3: Semantic Scholar enrichment
    log_callback("\n📚 Enriching with Semantic Scholar...")
    df_enriched = batch_enrich_dataframe(df_scraped, delay=s2_delay)
    enriched_path = f"{output_dir}/enriched_results_{today}.json"
    saving_to_json_or_csv(df_enriched, enriched_path)

    # Step 4: Compute author authority score
    log_callback("\n📊 Computing author authority scores...")
    df_scored = apply_author_authority_score(df_enriched, method="weighted")
    scored_path = f"{output_dir}/scored_results_{today}.json"
    saving_to_json_or_csv(df_scored, scored_path)
    
    df_end = df_scored
    
    # Step 5: Summarize using LLM
    if do_summary:
        log_callback("\n🧠 Summarizing with Qwen...")
        df_end, in_tok, out_tok = summarize_paper_qwen(df_end, model=summary_model)
        summarized_path = f"{output_dir}/summarized_results_{today}.json"
        saving_to_json_or_csv(df_end, summarized_path)
        log_callback(f"Token usage: input={in_tok}, output={out_tok}")
    else:
        log_callback("\n NO SUMMARY")
    

    log_callback(f"\n🏆 Ranking papers by: {ranking_strategy}...")
    df_ranked = rank_papers(df_end, strategy=ranking_strategy, top_k=top_k)
    ranked_path = f"{output_dir}/ranked_results_{today}.json"
    saving_to_json_or_csv(df_ranked, ranked_path)

    log_callback(f"\n✅ Done! Final top {top_k} results saved to {ranked_path}\n")
    pretty_print_papers_wrap(df_ranked)
    return df_ranked

if __name__ == "__main__":
    load_dotenv()

    parser = argparse.ArgumentParser(description="Run full AI paper pipeline.")
    parser.add_argument("--output_dir", type=str, default="Data")
    parser.add_argument("--days_back", type=int, default=3)
    parser.add_argument("--max_results", type=int, default=50)
    parser.add_argument("--s2_delay", type=float, default=1.0)
    parser.add_argument("--arxiv_delay", type=float, default=1.0)
    parser.add_argument("--summary_model", type=str, default="qwen-turbo")
    parser.add_argument("--ranking_strategy", type=str, default="author_authority_score_weighted")
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--do_summary", type=bool, default=False)
    parser.add_argument("--categories", type=list[str], default=["cs.AI", "cs.LG"])
    args = parser.parse_args()

    run_pipeline(
        output_dir=args.output_dir,
        categories=args.categories,
        days_back=args.days_back,
        max_results=args.max_results,
        s2_delay=args.s2_delay,
        arxiv_delay=args.arxiv_delay,
        summary_model=args.summary_model,
        ranking_strategy=args.ranking_strategy,
        top_k=args.top_k
    )
