# Meeting Transcript Analysis

A September 2025 Python prototype by Reza Barzegar. It reads a transcript, retrieves relevant indexed text for a summary, extracts a structured follow-up record, and returns a report with the result of sending the record to Notion.

The [project report](docs/Meeting%20Transcript%20Analysis%20-%20Project%20Report.pdf) presents the workflow, offline checks, and limitations.

## Workflow

1. `index_transcript.py` splits the configured transcript at a 1,500-character limit with a 200-character overlap target, then stores embeddings in Chroma. Ollama runs the configured `llama3` model locally.
2. `main.py` connects four stages in order. The summary uses retrieved context, extraction reads the incoming transcript, publication assembles a task request, and the final stage reports the summary and publication status.
3. `server.py` serves the workflow with FastAPI and LangServe at `/synapse`. `client.py` demonstrates the service request and prints the returned report.

## Publication scope

The extractor returns at most one action per transcript. It supplies a title, assignee name, and description, and the publication adapter adds the initial status. The destination expects a page title, plain-text assignee, and a select status.

The standard run and the standalone publication test can create real Notion records when configured. Use an HTTP substitute and a synthetic transcript for offline checks. The workflow can publish the same action again when replayed. A missing structured response or a connection failure without an HTTP response can interrupt report assembly.

The source does not include a pinned dependency manifest or measured extraction accuracy. The service expects the local model and an index containing the context relevant to the incoming transcript.
