import pandas as pd
import argparse
from pathlib import Path

def rank_papers(df: pd.DataFrame, strategy: str = "published_time", top_k: int = 10) -> pd.DataFrame:
    """
    Ranks a DataFrame of papers using one of the following strategies:
    - 'published_time': by published time (most recent first)
    - 'updated_time': by last updated time
    - 'ref_count': by number of references !!! paper_citation_count
    
    - 'author_authority_score_weighted': hIndex * log10(citations + 1)
    - 'author_authority_score_mean_hindex': avg h-index of authors
    - 'author_authority_score_mean_citations': avg citation count of authors
    """
    if strategy == "published_time":
        if "published" not in df.columns:
            raise ValueError("Missing 'published' column for time-based ranking.")
        df["published_dt"] = pd.to_datetime(df["published"])
        ranked = df.sort_values("published_dt", ascending=False)

    elif strategy == "updated_time":
        if "updated" not in df.columns:
            raise ValueError("Missing 'updated' column for time-based ranking.")
        df["updated_dt"] = pd.to_datetime(df["updated"])
        ranked = df.sort_values("updated_dt", ascending=False)

    elif strategy == "ref_count":
        ref_field = None
        if "referenceCount" in df.columns:
            ref_field = "referenceCount"
        elif "paper_reference_count" in df.columns:
            ref_field = "paper_reference_count"

        if not ref_field:
            raise ValueError("No reference count field found in DataFrame.")
        ranked = df.sort_values(ref_field, ascending=False)

    elif strategy == "cites_count":
        ref_field = None
        if "citationCount" in df.columns:
            ref_field = "citationCount"
        elif "paper_citation_count" in df.columns:
            ref_field = "paper_citation_count"

        if not ref_field:
            raise ValueError("No citation count field found in DataFrame.")
        ranked = df.sort_values(ref_field, ascending=False)

    elif strategy == "author_authority_score_weighted":
        col = "author_authority_score_weighted"
        if col not in df.columns:
            raise ValueError(f"Missing '{col}' column.")
        ranked = df.sort_values(col, ascending=False)

    elif strategy == "author_authority_score_mean_hindex":
        col = "author_authority_score_mean_hindex"
        if col not in df.columns:
            raise ValueError(f"Missing '{col}' column.")
        ranked = df.sort_values(col, ascending=False)

    elif strategy == "author_authority_score_mean_citations":
        col = "author_authority_score_mean_citations"
        if col not in df.columns:
            raise ValueError(f"Missing '{col}' column.")
        ranked = df.sort_values(col, ascending=False)

    else:
        raise ValueError(f"Unknown ranking strategy: '{strategy}'")

    return ranked.head(top_k).reset_index(drop=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rank papers based on chosen strategy.")
    parser.add_argument("--input_path", type=str, required=True, help="Path to JSON input file")
    parser.add_argument("--output_path", type=str, required=True, help="Path to save ranked JSON file")
    parser.add_argument("--strategy", type=str, default="published_time", help="Ranking strategy to use")
    parser.add_argument("--top_k", type=int, default=10, help="Number of top papers to select")
    args = parser.parse_args()

    # Load DataFrame
    df = pd.read_json(args.input_path)

    # Rank
    try:
        top_df = rank_papers(df, strategy=args.strategy, top_k=args.top_k)
    except ValueError as e:
        print(f"[Error] {e}")
        exit(1)

    # Save
    Path(args.output_path).parent.mkdir(parents=True, exist_ok=True)
    top_df.to_json(args.output_path, orient="records", indent=2)
    print(f"✅ Saved ranked results to {args.output_path}")
