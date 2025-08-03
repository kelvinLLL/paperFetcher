import os
import textwrap
import pandas as pd
import sys

def saving_to_json_or_csv(df, file_path):
  if not os.path.exists("Data"):
    os.makedirs("Data")
    print("Data folder created.")
  else:
    print("Data folder already exists.")
  df.to_json(f"{file_path}", orient="records", indent=2)
  print(f"saving to {file_path}")



def pretty_print_papers_wrap(df: pd.DataFrame, max_entries: int = 5, width: int = 100, file_=sys.stdout):
    """
    Nicely prints key info from the top-ranked DataFrame of papers with wrapped text.
    Shows title, authors, category, date, abstract, summary, and URL.
    """
    for idx, row in df.head(max_entries).iterrows():
        print("=" * width, file=file_)
        print(f"📄 {idx+1}. {row.get('title', 'N/A')}", file=file_)
        print(f"📚 Category: {row.get('primary_category', 'N/A')}", file=file_)
        print(f"🗓️ Published: {row.get('published', 'N/A')}", file=file_)
        print(f"🔗 URL: {row.get('link_abs', row.get('url', 'N/A'))}", file=file_)

        # Authors
        authors_raw = row.get("authors", [])
        if isinstance(authors_raw, list):
            if isinstance(authors_raw[0], dict) and "name" in authors_raw[0]:
                author_names = [a["name"] for a in authors_raw]
            else:
                author_names = authors_raw
            author_str = ", ".join(author_names)
        else:
            author_str = str(authors_raw)
        print(f"👨‍🔬 Authors: {author_str}", file=file_)

        # Abstract
        abstract = row.get("abstract", "N/A")
        print("\n📌 Abstract:", file=file_)
        print(textwrap.fill(abstract, width=width), file=file_)

        # LLM summary
        if "summary" in row and row["summary"]:
            print("\n🧠 LLM Summary:", file=file_)
            print(textwrap.fill(row["summary"], width=width), file=file_)

        print("=" * width + "\n", file=file_)

def df_to_html_table(df, max_rows=10) -> str:
    """
    Convert top `max_rows` of a DataFrame to a clean HTML table string.
    Useful for embedding in web pages.
    """
    if df is None or df.empty:
        return "<p>No data available.</p>"

    subset = df.head(max_rows)
    html = subset.to_html(
        classes="dataframe",
        index=False,
        border=1,
        justify="center",
        escape=False,
        na_rep="N/A"
    )
    return f"""
    <style>
        .dataframe {{
            border-collapse: collapse;
            width: 100%;
        }}
        .dataframe th, .dataframe td {{
            border: 1px solid #ccc;
            padding: 8px;
            text-align: left;
        }}
        .dataframe th {{
            background-color: #f2f2f2;
        }}
        .dataframe tr:nth-child(even) {{
            background-color: #f9f9f9;
        }}
    </style>
    {html}
    """

