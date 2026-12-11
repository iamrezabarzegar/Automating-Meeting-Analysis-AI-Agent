"""Offline check of the meeting workflow with simulated model responses.

The script runs the project's code unchanged, with two substitutes:

- a small local HTTP server answers the Ollama API calls (chat and embeddings)
  with fixed responses, so no model is needed; every summary it returns starts
  with [simulated];
- a recorder replaces the HTTP call to the Notion API, so nothing leaves the
  machine and no credentials are needed.

It indexes transcripts/sample_meeting.txt into a temporary Chroma store with
index_transcript.py, runs the seven cases of Table 1 of the project report
through the compiled workflow from main.py, serves the workflow through FastAPI
and LangServe (server.py), and writes the input and the returned report to a
figure.

Usage, from the repository root:
    python examples/offline_check.py [--out offline_output]
"""
import argparse
import contextlib
import hashlib
import io
import json
import os
import shutil
import socket
import sys
import tempfile
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUMMARY = ("[simulated] John opened the Q4 launch meeting and asked Sarah to have the press release ready by next "
           "Friday. Mike agreed to update the slides with the new revenue projections.")
TASK = {"task_title": "Update Slides with New Revenue Projections", "assignee_name": "Mike",
        "task_description": "[simulated] Update the launch slides with the new revenue projections "
                            "discussed in the Q4 launch meeting."}
NO_TASK = {"task_title": "NO MORE TASKS", "assignee_name": "none",
           "task_description": "[simulated] No clear action item remains."}
NOT_JSON = "[simulated] The transcript contains no task I can extract."
PAGE_ID = "00000000-0000-4000-8000-000000000001"

reply = {"extraction": TASK, "notion": "success"}
model_calls, notion_requests = [], []


def embed(text, dim=32):
    """Deterministic stand-in embedding: hashed word counts, normalized."""
    v = [0.0] * dim
    for word in text.lower().split():
        v[int(hashlib.sha256(word.encode()).hexdigest(), 16) % dim] += 1.0
    norm = sum(x * x for x in v) ** 0.5 or 1.0
    return [x / norm for x in v]


class FakeOllama(BaseHTTPRequestHandler):
    """Answers the three Ollama endpoints the code uses."""
    def _send(self, body, ctype="application/json"):
        data = body.encode()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if self.path == "/api/embed":
            texts = body.get("input")
            texts = [texts] if isinstance(texts, str) else texts
            return self._send(json.dumps({"model": body.get("model"), "embeddings": [embed(t) for t in texts]}))
        if self.path == "/api/embeddings":
            return self._send(json.dumps({"embedding": embed(body.get("prompt", ""))}))
        if self.path != "/api/chat":
            self.send_response(404)
            self.end_headers()
            return
        structured = bool(body.get("format") or body.get("tools"))
        model_calls.append("extraction" if structured else "summary")
        message = {"role": "assistant", "content": SUMMARY}
        if structured:
            ext = reply["extraction"]
            if body.get("tools") and isinstance(ext, dict):
                message = {"role": "assistant", "content": "",
                           "tool_calls": [{"function": {"name": body["tools"][0]["function"]["name"], "arguments": ext}}]}
            else:
                message = {"role": "assistant", "content": ext if isinstance(ext, str) else json.dumps(ext)}
        base = {"model": body.get("model"), "created_at": "2026-12-11T00:00:00Z"}
        final = dict(base, message={"role": "assistant", "content": ""}, done=True, done_reason="stop",
                     total_duration=0, load_duration=0, prompt_eval_count=0, prompt_eval_duration=0,
                     eval_count=0, eval_duration=0)
        if body.get("stream", True):
            self._send(json.dumps(dict(base, message=message, done=False)) + "\n" + json.dumps(final) + "\n",
                       "application/x-ndjson")
        else:
            final["message"] = message
            self._send(json.dumps(final))

    def log_message(self, *args):
        pass


def fake_post(url, headers=None, data=None, **kwargs):
    """Stands in for requests.post in tools/notion.py and records the request."""
    notion_requests.append({"url": url, "payload": json.loads(data),
                            "authorization_header_present": bool((headers or {}).get("Authorization"))})
    if reply["notion"] == "connection":
        raise requests.exceptions.ConnectionError("simulated connection failure, no response")
    resp = requests.models.Response()
    resp.url = url
    resp.headers["Content-Type"] = "application/json"
    if reply["notion"] == "reject":
        resp.status_code = 400
        resp._content = json.dumps({"object": "error", "status": 400, "code": "validation_error",
                                    "message": "simulated rejection"}).encode()
    else:
        resp.status_code = 200
        resp._content = json.dumps({"object": "page", "id": PAGE_ID}).encode()
    return resp


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def quietly(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def figure(transcript, report, path):
    import textwrap
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    def wrap(text, width=88):
        out = []
        for line in text.splitlines():
            indent = " " * (len(line) - len(line.lstrip()))
            out += textwrap.wrap(line, width, subsequent_indent=indent) or [""]
        return out

    top = wrap(transcript.strip())
    bottom = wrap(report.strip())
    line_h, gap, pad = 0.205, 0.22, 0.14
    h_top = pad * 2 + 0.33 + line_h * len(top)
    h_bot = pad * 2 + 0.33 + line_h * len(bottom)
    width, height = 9.75, h_top + h_bot + gap
    fig = plt.figure(figsize=(width, height), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")
    for y0, h, title, lines in ((h_bot + gap, h_top, "Input: transcripts/sample_meeting.txt", top),
                                (0.0, h_bot, "Report returned by the workflow (simulated model responses, "
                                             "Notion request recorded locally)", bottom)):
        ax.add_patch(FancyBboxPatch((0.04, y0 + 0.02), width - 0.08, h - 0.04, boxstyle="round,pad=0,rounding_size=0.08",
                                    facecolor="#f5f6f8", edgecolor="#9aa0a6", linewidth=1.2))
        ax.text(0.2, y0 + h - pad - 0.05, title, fontsize=11.5, fontweight="bold", color="#1f2a37", va="top",
                family="DejaVu Sans")
        for i, line in enumerate(lines):
            ax.text(0.2, y0 + h - pad - 0.45 - i * line_h, line, fontsize=10.5, family="DejaVu Sans Mono",
                    color="#111111", va="top")
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="offline_output", help="folder for the figure and the results")
    args = ap.parse_args()
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)

    port = free_port()
    server = ThreadingHTTPServer(("127.0.0.1", port), FakeOllama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    os.environ["OLLAMA_HOST"] = "http://127.0.0.1:%d" % port
    os.environ["NOTION_API_SECRET"] = "secret_offline_check"
    os.environ["NOTION_DATABASE_ID"] = "00000000000040008000000000000000"
    os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")

    work = tempfile.mkdtemp(prefix="meeting_check_")
    os.makedirs(os.path.join(work, "transcripts"))
    shutil.copy(os.path.join(ROOT, "transcripts", "sample_meeting.txt"), os.path.join(work, "transcripts"))
    os.chdir(work)                      # config.py uses paths relative to the working folder
    sys.path.insert(0, ROOT)

    import index_transcript
    quietly(index_transcript.main)
    import tools.notion as notion
    notion.requests = types.SimpleNamespace(post=fake_post, exceptions=requests.exceptions)
    from main import build_agent
    app = quietly(build_agent)
    transcript = open(os.path.join("transcripts", "sample_meeting.txt")).read()

    def run(extraction, notion_mode):
        reply.update(extraction=extraction, notion=notion_mode)
        before = len(notion_requests)
        try:
            final = quietly(app.invoke, {"transcript": transcript})
            return len(notion_requests) - before, "report", final["final_report"]
        except Exception as exc:  # the run stops before the report is assembled
            return len(notion_requests) - before, "stopped", "%s: %s" % (type(exc).__name__, str(exc).splitlines()[0][:160])

    cases = []
    n, kind, text = run(TASK, "success")
    payload = notion_requests[-1]["payload"]
    mapped = (payload["properties"]["Name"]["title"][0]["text"]["content"] == TASK["task_title"]
              and payload["properties"]["Assignee"]["rich_text"][0]["text"]["content"] == TASK["assignee_name"]
              and payload["children"][0]["paragraph"]["rich_text"][0]["text"]["content"] == TASK["task_description"]
              and payload["properties"]["Status"]["select"]["name"] == "Not started")
    success_report = text
    cases.append(("One structured action", n, kind, "fields mapped correctly: %s" % mapped))
    n, kind, text = run(NO_TASK, "success")
    cases.append(("No-action marker", n, kind, "no-action status in report: %s" % ("No action items were extracted." in text)))
    try:
        notion.CreateNotionTaskSchema(task_title=TASK["task_title"], task_description=TASK["task_description"])
        schema = "accepted"
    except Exception as exc:
        schema = "rejected (%s)" % type(exc).__name__
    cases.append(("Missing assignee", None, "schema check", "direct schema check: %s" % schema))
    n, kind, text = run(NOT_JSON, "success")
    cases.append(("No structured model result (reply is not valid JSON)", n, kind, text if kind == "stopped" else "report assembled"))
    n, kind, text = run(TASK, "reject")
    line = next((l for l in text.splitlines() if l.startswith("Error:")), text)
    cases.append(("HTTP rejection with response (400)", n, kind, line))
    n, kind, text = run(TASK, "connection")
    if kind == "report":
        text = next((l for l in text.splitlines() if l.startswith("Error:")), text)
    cases.append(("Connection error without response", n, kind, text))
    n1, _, _ = run(TASK, "success")
    n2, kind, _ = run(TASK, "success")
    cases.append(("Same structured action submitted twice", n1 + n2, kind, "one request per run"))

    reply.update(extraction=TASK, notion="success")
    from fastapi.testclient import TestClient
    import server as service
    client = TestClient(service.app)
    resp = quietly(client.post, "/synapse/invoke", json={"input": {"transcript": transcript}})
    served = resp.json().get("output", {}).get("final_report") if resp.status_code == 200 else None

    figure(transcript, success_report, os.path.join(out, "offline-check-report.png"))
    with open(os.path.join(out, "report.md"), "w") as f:
        f.write(success_report.strip() + "\n")
    with open(os.path.join(out, "notion_request.json"), "w") as f:
        json.dump(notion_requests[0], f, indent=2)
    summary = {"cases": [dict(zip(("case", "captured_requests", "outcome", "detail"), c)) for c in cases],
               "langserve_status": resp.status_code, "langserve_same_report": served == success_report,
               "model_calls": len(model_calls)}
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("%-52s %-9s %-12s %s" % ("Case", "Requests", "Outcome", "Detail"))
    for case, n, kind, detail in cases:
        print("%-52s %-9s %-12s %s" % (case, "n/a" if n is None else n, kind, detail))
    print("\nFastAPI and LangServe: HTTP %d, same report as the direct run: %s" % (resp.status_code, served == success_report))
    print("Figure, report.md, notion_request.json and summary.json written to %s" % out)
    server.shutdown()
    os.chdir(ROOT)
    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
