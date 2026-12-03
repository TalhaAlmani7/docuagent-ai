"""DocuAgent AI — evaluation dashboard (GET /dashboard).

A single self-contained HTML page: no build step, no JavaScript
framework, just fetch() calls to the API. Shows the latest eval
summary, the documents in the corpus, recent questions, and a small
ask box so the demo can be tried from the browser.
"""

import html


def render(eval_summary: dict | None, documents: list[dict],
           recent: list[dict]) -> str:
    total = eval_summary["total"] if eval_summary else 0
    answered = eval_summary["answered_from_docs"] if eval_summary else 0
    rate = eval_summary["citation_hit_rate"] if eval_summary else 0.0
    pct = f"{rate * 100:.1f}%"

    doc_rows = "".join(
        f"<tr><td>{html.escape(d['filename'])}</td>"
        f"<td>{d['chunks']}</td>"
        f"<td>{html.escape(d['created_at'][:10])}</td></tr>"
        for d in documents
    ) or "<tr><td colspan='3'>No documents yet — ingest the samples or upload one.</td></tr>"

    ask_rows = "".join(
        f"<tr><td>{html.escape(a['question'])}</td>"
        f"<td>{html.escape(', '.join(a['sources_used']) or '—')}</td></tr>"
        for a in recent
    ) or "<tr><td colspan='2'>No questions asked yet.</td></tr>"

    eval_rows = ""
    if eval_summary:
        eval_rows = "".join(
            f"<tr><td>{html.escape(q['question'])}</td>"
            f"<td>{html.escape(q['expected_document'])}</td>"
            f"<td>{'yes' if q['hit'] else 'no'}</td></tr>"
            for q in eval_summary["per_question"]
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>DocuAgent AI — Dashboard</title>
<style>
body {{ font-family: system-ui, sans-serif; max-width: 900px; margin: 2rem auto; padding: 0 1rem; color: #1a1a1a; }}
h1 {{ font-size: 1.6rem; }} h2 {{ font-size: 1.2rem; margin-top: 2rem; }}
.cards {{ display: flex; gap: 1rem; }} .card {{ border: 1px solid #ccc; border-radius: 8px; padding: 1rem; flex: 1; }}
.card b {{ font-size: 1.8rem; display: block; }}
table {{ border-collapse: collapse; width: 100%; }} td, th {{ border: 1px solid #ddd; padding: 0.4rem 0.6rem; text-align: left; font-size: 0.9rem; }}
textarea {{ width: 100%; height: 3rem; }} button {{ padding: 0.5rem 1rem; margin-top: 0.5rem; }}
pre {{ white-space: pre-wrap; background: #f6f6f6; padding: 1rem; border-radius: 8px; }}
.note {{ color: #555; font-size: 0.9rem; }}
</style>
</head>
<body>
<h1>DocuAgent AI — clinic document Q&amp;A</h1>
<p class="note">Local demo corpus: 5 sample documents written for this project
(Bright Smile Dental Clinic is fictional). Answers come only from the
documents — if the documents do not cover a question, the system says so.</p>

<h2>Evaluation (golden set)</h2>
<div class="cards">
  <div class="card"><b>{total}</b>golden questions</div>
  <div class="card"><b>{answered}</b>answered from documents</div>
  <div class="card"><b>{pct}</b>citation hit rate</div>
</div>
<p class="note">Run a fresh evaluation any time: <a href="/eval">GET /eval</a></p>
<table><tr><th>Question</th><th>Expected document</th><th>Citation hit</th></tr>{eval_rows}</table>

<h2>Ask a question</h2>
<textarea id="q" placeholder="e.g. How much does a root canal cost?"></textarea><br>
<button onclick="ask()">Ask</button>
<pre id="answer">The answer and its citations will appear here.</pre>
<script>
async function ask() {{
  const q = document.getElementById('q').value.trim();
  if (!q) return;
  document.getElementById('answer').textContent = 'Thinking…';
  const r = await fetch('/ask', {{method: 'POST', headers: {{'Content-Type': 'application/json'}}, body: JSON.stringify({{question: q}})}});
  const j = await r.json();
  document.getElementById('answer').textContent = j.answer + '\\n\\nSources: ' + (j.sources_used || []).join(', ');
}}
</script>

<h2>Documents in the corpus</h2>
<table><tr><th>File</th><th>Chunks</th><th>Added</th></tr>{doc_rows}</table>

<h2>Recent questions</h2>
<table><tr><th>Question</th><th>Sources used</th></tr>{ask_rows}</table>
</body>
</html>"""
