import os
import time
import argparse
import pandas as pd
from tqdm import tqdm
import dashscope
from dashscope import Generation
from dotenv import load_dotenv
from utils.utils import saving_to_json_or_csv


# Load API key
load_dotenv()
print("✅ Loaded API Key:", os.getenv("DASHSCOPE_API_KEY") is not None)

dashscope.api_key = os.getenv("DASHSCOPE_API_KEY")
print("✅ dashscope.api_key is set:", dashscope.api_key is not None)

def summarize_paper_qwen(title, abstract, category, max_retries=3):
    """
    Uses Qwen API to summarize a paper using its title, abstract, and category.
    Returns a dict with summary and token usage.
    """
    prompt = (
        f"You are an AI assistant that summarizes academic papers.\n\n"
        f"Here is a paper:\n"
        f"Title: {title}\n"
        f"Category: {category}\n"
        f"Abstract: {abstract}\n\n"
        f"Please generate a clear and concise 2-3 sentence summary of the key contribution of this paper."
    )

    for attempt in range(max_retries):
        try:
            response = Generation.call(
                model="qwen-turbo",  # adjust based on tier
                prompt=prompt,
                result_format="message",
            )
            summary = response.output.choices[0].message.content
            usage = response.usage
            return {
                "summary": summary,
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
            }
        except Exception as e:
            print(f"[Error] Qwen summarization failed (attempt {attempt+1}): {e}")
            time.sleep(1.5)

    return {"summary": None, "input_tokens": 0, "output_tokens": 0}


def summarize_dataframe(df: pd.DataFrame, delay=0.0) -> tuple[pd.DataFrame, int, int]:
    """
    Applies Qwen summarization to all rows in a DataFrame.
    Returns: (updated DataFrame, total_input_tokens, total_output_tokens)
    """
    total_input_tokens = 0
    total_output_tokens = 0
    summaries = []
    
    for _, row in tqdm(df.iterrows(), total=len(df)):
        result = summarize_paper_qwen(
            title=row["title"],
            abstract=row["abstract"],
            category=row.get("primary_category", "")
        )
        total_input_tokens += result["input_tokens"]
        total_output_tokens += result["output_tokens"]
        summaries.append(result)
        if delay > 0:
            time.sleep(delay)

    df_out = df.copy()
    df_out["summary"] = [r["summary"] for r in summaries]
    df_out["input_tokens"] = [r["input_tokens"] for r in summaries]
    df_out["output_tokens"] = [r["output_tokens"] for r in summaries]

    return df_out, total_input_tokens, total_output_tokens


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Summarize papers using Qwen.")
    parser.add_argument("--input_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--usage_path", type=str, default="qwen_usage_summary.txt")
    parser.add_argument("--delay", type=float, default=0.0)
    parser.add_argument("--max_rows", type=int, default=5, help="Maximum number of papers to summarize.")

    args = parser.parse_args()

    df_input = pd.read_json(args.input_path)
    if args.max_rows is not None:
        df_input = df_input.head(args.max_rows)

    df_summary, input_tokens, output_tokens = summarize_dataframe(df_input, delay=args.delay)
        
    saving_to_json_or_csv(df_summary, args.output_path)

    # Save token usage
    with open(args.usage_path, "w") as f:
        f.write(f"Total input tokens: {input_tokens}\n")
        f.write(f"Total output tokens: {output_tokens}\n")
    print("🔢 Input tokens:", input_tokens)
    print("🔢 Output tokens:", output_tokens)
