import math
import pandas as pd
import argparse
from utils.utils import saving_to_json_or_csv


def compute_author_authority_score(author_profiles: list, method: str = "mean_hindex") -> float:
    """
    Computes a single authority score from a list of author profiles.

    Methods:
    - "mean_hindex": average h-index
    - "mean_citations": average citation count
    - "weighted": hIndex * log10(citationCount + 1)
    """
    if not author_profiles:
        return None

    if method == "mean_hindex":
        scores = [a["hIndex"] for a in author_profiles if "hIndex" in a]
        return sum(scores) / len(scores) if scores else None

    elif method == "mean_citations":
        scores = [a["citationCount"] for a in author_profiles if "citationCount" in a]
        return sum(scores) / len(scores) if scores else None

    elif method == "weighted":
        scores = []
        for a in author_profiles:
            h = a.get("hIndex", 0)
            c = a.get("citationCount", 0)
            scores.append(h * math.log10(c + 1))
        return sum(scores) / len(scores) if scores else None

    else:
        raise ValueError(f"Unknown method: {method}")


def apply_author_authority_score(df: pd.DataFrame, method="mean_hindex") -> pd.DataFrame:
    """
    Adds a new column to the DataFrame with author authority scores.
    Column name: author_authority_score_{method}
    """
    scores = []
    for authors in df.get("s2_author_profiles", []):
        score = compute_author_authority_score(authors, method)
        scores.append(score)
    df[f"author_authority_score_{method}"] = scores
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute author authority scores.")
    parser.add_argument("--input_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--method", type=str, default="weighted", choices=["mean_hindex", "mean_citations", "weighted"])
    
    args = parser.parse_args()
    df = pd.read_json(args.input_path)
    scored_df = apply_author_authority_score(df, method=args.method)
    saving_to_json_or_csv(scored_df, args.output_path)
    