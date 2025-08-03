from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from typing import List
from pipeline_runner import run_pipeline  # your pipeline
from pyngrok import ngrok
import uvicorn
import nest_asyncio
import threading

# Enable asyncio inside Jupyter / Colab
nest_asyncio.apply()

app = FastAPI()

# Allow all CORS for dev
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/run")
def run(
    days_back: int = 3,
    max_results: int = 50,
    categories: List[str] = Query(["cs.AI", "cs.LG"]),
    ranking_strategy: str = "author_authority_score_weighted",
    top_k: int = 10,
    do_summary: bool = False,
):
    df_result = run_pipeline(
        categories=categories,
        days_back=days_back,
        max_results=max_results,
        ranking_strategy=ranking_strategy,
        top_k=top_k,
        do_summary=do_summary,
    )
    return {"results": df_result.to_dict(orient="records")}

# Start uvicorn in a thread and open with ngrok
def start_ngrok_uvicorn():
    public_url = ngrok.connect(8000)
    print(f"🔗 Public FastAPI URL: {public_url}/docs")

    # Run uvicorn in the background
    config = uvicorn.Config(app, host="0.0.0.0", port=8000, log_level="info")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run)
    thread.start()

if __name__ == "__main__":
    start_ngrok_uvicorn()
