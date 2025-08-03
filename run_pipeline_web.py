from flask import Flask, request, render_template_string
from threading import Thread
from pyngrok import ngrok
import os
import sys
from io import StringIO

sys.path.append(os.path.dirname(__file__))
from pipeline_runner import run_pipeline
from utils.utils import pretty_print_papers_wrap, df_to_html_table

app = Flask(__name__)

HTML_FORM = """
<!DOCTYPE html>
<html>
<head><title>AI Paper Ranker</title></head>
<body>
    <h2>Run AI Paper Ranking Pipeline</h2>
    <form method="post">
        <label>Output Directory:</label><br>
        <input type="text" name="output_dir" value="Data"><br>

        <label>Categories (comma separated):</label><br>
        <input type="text" name="categories" value="cs.AI,cs.LG"><br>

        <label>Days Back: <span id="daysVal">3</span></label><br>
        <input type="range" name="days_back" min="1" max="10" value="3" oninput="daysVal.innerText = this.value"><br>

        <label>Max Results: <span id="maxVal">50</span></label><br>
        <input type="range" name="max_results" min="2" max="100" step="10" value="50" oninput="maxVal.innerText = this.value"><br>

        <label>Top K: <span id="topVal">10</span></label><br>
        <input type="range" name="top_k" min="1" max="20" value="10" oninput="topVal.innerText = this.value"><br>

        <label>Ranking Strategy:</label><br>
        <select name="ranking_strategy">
            <option value="published_time">published_time</option>
            <option value="updated_time">updated_time</option>
            <option value="ref_count">ref_count</option>
            <option value="cites_count">cites_count</option>
            <option value="author_authority_score_weighted">author_authority_score_weighted</option>
            <option value="author_authority_score_mean_hindex">author_authority_score_mean_hindex</option>
            <option value="author_authority_score_mean_citations">author_authority_score_mean_citations</option>
        </select><br>

        <label>Enable Summary:</label>
        <input type="checkbox" name="do_summary"><br><br>

        <input type="submit" value="Run">
    </form>
</body>
</html>
"""

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        output_dir = request.form.get('output_dir', 'Data')
        categories = request.form.get('categories', 'cs.AI,cs.LG').split(',')
        days_back = int(request.form.get('days_back', 3))
        max_results = int(request.form.get('max_results', 50))
        top_k = int(request.form.get('top_k', 10))
        ranking_strategy = request.form.get('ranking_strategy', 'author_authority_score_weighted')
        do_summary = 'do_summary' in request.form

        log_lines = []

        def capture_log(msg):
            log_lines.append(msg)

        df = run_pipeline(
            output_dir=output_dir,
            categories=categories,
            days_back=days_back,
            max_results=max_results,
            s2_delay=1.0,
            arxiv_delay=1.0,
            summary_model="qwen-turbo",
            ranking_strategy=ranking_strategy,
            top_k=top_k,
            do_summary=do_summary,
            log_callback=capture_log
        )

        buffer = StringIO()
        pretty_print_papers_wrap(df, max_entries=top_k, width=100, file_=buffer)
        summary_output = buffer.getvalue()

        logs_html = "<br>".join(log_lines)
        table_html = df_to_html_table(df, max_rows=top_k)
        return f"""
        <h3>✅ Pipeline Completed!</h3>
        <h4>📋 Logs:</h4>
        <pre>{logs_html}</pre>
        <hr>
        <h4>🏆 Pretty Summary:</h4>
        <pre>{summary_output}</pre>
        <hr>
        <h4>📊 Full DataFrame (Top {top_k} Rows):</h4>
        {table_html}
        <a href="/">Go Back</a>
        """

    return render_template_string(HTML_FORM)

def start_ngrok():
    public_url = ngrok.connect(5000)
    print(" * ngrok tunnel URL:", public_url)

if __name__ == '__main__':
    Thread(target=start_ngrok).start()
    app.run(port=5000)
