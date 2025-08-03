from flask import Flask, request, render_template_string, Response
from threading import Thread
from pyngrok import ngrok
from queue import Queue
import os
import sys

# Add project dir to path
sys.path.append(os.path.dirname(__file__))
from pipeline_runner import run_pipeline

app = Flask(__name__)
log_queue = Queue()

# HTML with full form + log display
HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
    <title>AI Paper Ranker</title>
</head>
<body>
    <h2>Run AI Paper Ranking Pipeline</h2>
    <form method="post">
        <label>Days Back:</label>
        <input type="number" name="days_back" min="1" max="10" value="3"><br>

        <label>Max Results:</label>
        <input type="number" name="max_results" min="10" max="100" step="10" value="50"><br>

        <label>Top K:</label>
        <input type="number" name="top_k" min="1" max="20" value="10"><br>

        <label>Ranking Strategy:</label>
        <select name="ranking_strategy">
            <option value="published_time">published_time</option>
            <option value="updated_time">updated_time</option>
            <option value="ref_count">ref_count</option>
            <option value="author_authority_score_weighted" selected>author_authority_score_weighted</option>
            <option value="author_authority_score_mean_hindex">author_authority_score_mean_hindex</option>
            <option value="author_authority_score_mean_citations">author_authority_score_mean_citations</option>
        </select><br>

        <label>Enable Summary:</label>
        <input type="checkbox" name="do_summary"><br><br>

        <input type="submit" value="Run Pipeline">
    </form>

    <h3>Live Logs:</h3>
    <pre id="logbox" style="background:#f0f0f0; padding:10px; height:400px; overflow:auto;"></pre>

    <script>
        const evtSource = new EventSource("/events");
        evtSource.onmessage = function(event) {
            const logBox = document.getElementById("logbox");
            logBox.textContent += event.data + "\\n";
            logBox.scrollTop = logBox.scrollHeight;
        };
    </script>
</body>
</html>
"""

@app.route('/', methods=["GET", "POST"])
def index():
    if request.method == "POST":
        days_back = int(request.form.get("days_back", 3))
        max_results = int(request.form.get("max_results", 50))
        top_k = int(request.form.get("top_k", 10))
        ranking_strategy = request.form.get("ranking_strategy", "author_authority_score_weighted")
        do_summary = 'do_summary' in request.form

        def log_callback(msg: str):
            log_queue.put(msg)

        def background_task():
            run_pipeline(
                days_back=days_back,
                max_results=max_results,
                top_k=top_k,
                ranking_strategy=ranking_strategy,
                do_summary=do_summary,
                log_callback=log_callback
            )
        Thread(target=background_task).start()

    return render_template_string(HTML_PAGE)

@app.route("/events")
def stream_logs():
    def event_stream():
        while True:
            msg = log_queue.get()
            yield f"data: {msg}\n\n"
    return Response(event_stream(), content_type="text/event-stream")

def start_ngrok():
    public_url = ngrok.connect(5000)
    print("🌍 Public URL:", public_url)

if __name__ == "__main__":
    Thread(target=start_ngrok).start()
    app.run(port=5000)
