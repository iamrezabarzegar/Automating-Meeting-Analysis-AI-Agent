# Meeting Transcript Analysis

A Python service that reads a meeting transcript, writes a summary with context retrieved from an index of the transcript, extracts one follow-up task as a structured record, files that task in a Notion database and returns a Markdown report. The language model runs locally: Llama 3 through Ollama. LangGraph connects the four stages, Chroma stores the index, and FastAPI with LangServe serves the workflow over HTTP. I built it in September 2025.

![Workflow: transcript chunks indexed offline in Chroma supply context to the summary stage, followed by extracting one action, sending the task record and assembling the report](docs/images/workflow.png)

*The indexing step and the four stages of a request. The dashed arrow is retrieval; the extraction stage reads the original transcript.*

## What it does

1. `index_transcript.py` splits the transcript into chunks, embeds them with Ollama and stores them in a local Chroma index.
2. The **summary** stage retrieves the chunks closest to the transcript and asks the model for a concise summary.
3. The **extraction** stage asks the model for one task as a structured record with a title, an assignee and a description.
4. The **publication** stage creates a page for that task in a Notion database.
5. The **report** stage combines the summary and the result of the Notion request into a Markdown report.

`main.py` runs the workflow once on `transcripts/sample_meeting.txt` and prints the report. `server.py` serves the same workflow at `/synapse`, and `client.py` sends the sample transcript to it.

## How it works

**Indexing.** A `RecursiveCharacterTextSplitter` cuts the transcript into chunks of up to 1,500 characters with a 200-character overlap and keeps each chunk's start offset. `OllamaEmbeddings` with the `llama3` model embeds the chunks, and Chroma persists them in `./vector_store`. Indexing is a separate step, so the index must already hold the material the summary should draw on.

**State.** The stages share one dictionary, defined in `graph_state.py`: `transcript`, `summary`, `action_items`, `notion_results` and `final_report`. Each stage returns only the fields it changes, and `main.py` wires the stages in a fixed order with a LangGraph `StateGraph`.

**Summary.** The transcript is the retrieval query. The retrieved chunks and the full transcript go into one template, and `ChatOllama` with temperature 0 writes the summary.

**Extraction.** `with_structured_output` binds the Pydantic schema `CreateNotionTaskSchema` to the model, so its reply must be a JSON object with three required strings: `task_title`, `assignee_name` and `task_description`. A reply with the title `NO MORE TASKS` means there is nothing to file, and the stage returns an empty list. Otherwise it returns a list with the one record.

**Publication.** `tools/notion.py` turns the record into a `POST https://api.notion.com/v1/pages` request (API version `2022-06-28`) and maps the fields as follows:

![Field mapping: task title to page name, assignee name to assignee text, task description to paragraph body, and a default status of Not started](docs/images/notion-field-mapping.png)

The target database needs three properties with these exact names:

| Property | Notion type | Filled with |
|---|---|---|
| `Name` | Title | the task title |
| `Assignee` | Text | the assignee's first name |
| `Status` | Select, with an option called `Not started` | always `Not started` |

The task description becomes a paragraph in the page body.

**Report.** The last stage writes a Markdown report with a "Meeting Summary" section and a "Task Creation Log" that holds the success or error message of each Notion request.

**Service.** `server.py` builds the workflow once and mounts it with LangServe at `/synapse`, which provides `/synapse/invoke`, `/synapse/batch`, `/synapse/stream` and an interactive playground. The input is `{"input": {"transcript": "..."}}`.

## Offline check

The original runs depended on a local Llama 3 model and a private Notion workspace, so I wrote [`examples/offline_check.py`](examples/offline_check.py) to repeat the important paths without either. It runs the project's code unchanged with two substitutes: a small local server answers the Ollama API with fixed replies (every summary it returns starts with `[simulated]`), and a recorder takes the place of the HTTP call to Notion, so nothing leaves the machine. It indexes the sample transcript into a temporary Chroma store, runs seven cases through the compiled workflow and calls the FastAPI service once.

| Case | Notion requests | Result |
|---|---|---|
| One structured action | 1 | Report with the summary and a success line; fields mapped as above |
| No-action reply (`NO MORE TASKS`) | 0 | Report says that no action items were extracted |
| Record without an assignee | n/a | The schema rejects it with a `ValidationError` |
| Reply that is not valid JSON | 0 | Extraction raises `OutputParserException`; no report |
| Notion rejects the request (HTTP 400) | 1 | Report with the status code and Notion's error message |
| Connection fails, no response | 1 | Report with an error line saying that Notion did not answer |
| Same action submitted twice | 2 | One request per run; nothing detects the repeat |

The successful case produced exactly one request, with every field in the place the mapping above shows. Through FastAPI and LangServe, `/synapse/invoke` answered HTTP 200 with the same report. These results are from a run on 11 December 2026 (Python 3.11, LangChain 0.3.30, LangGraph 0.6.11, LangServe 0.3.3, Chroma 1.5.9, Linux, 13 s).

![The sample transcript and the Markdown report returned by the workflow with simulated model responses](docs/images/offline-check-report.png)

*Input and returned report in the successful case of the offline check. The model replies are simulated; the report is assembled by the project's own code.*

The failure cases matter as much as the successful one. The offline check found two faults in the error handling, which I fixed; the table above shows the fixed behavior:

- **Rejected request.** When Notion answers with an error status, the report line carries the status code and Notion's error message. The original handler tested `if e.response:`, and a `requests` response with an error status evaluates as false, so it printed `Details: No response body.` and never read the error. In December 2026 I changed the test to compare the response with `None`.
- **No response at all.** When the connection fails, the report now says that Notion did not answer. The original handler read `e.response.status_code` on a response that did not exist, and the resulting `AttributeError` stopped the run before the report was assembled.
- **Unusable model reply.** A reply that is not valid JSON makes the extraction stage raise, and the report is lost as well.
- **Repeated runs.** Running the same transcript twice files the same task twice. Nothing checks for earlier submissions.

## Running it

You need Python 3.11, [Ollama](https://ollama.com) with the Llama 3 model, and a Notion integration with access to a database shaped as in the table above.

```bash
python -m pip install -r requirements.txt
ollama pull llama3
cp .env.example .env        # then set NOTION_API_SECRET and NOTION_DATABASE_ID
python index_transcript.py  # builds ./vector_store from transcripts/sample_meeting.txt
python main.py              # runs the workflow once and prints the report
```

To use the HTTP service, start it in one terminal and send the sample transcript from another:

```bash
python -m uvicorn server:app --port 8000
python client.py
```

To repeat the offline check, which needs neither Ollama nor Notion:

```bash
python examples/offline_check.py --out offline_output
```

It prints the table above and writes the figure, the report, the recorded Notion request and a `summary.json` file to `offline_output/`.

## Tests

The two test scripts call the real services:

- `test_notion_tool.py` creates one task in your Notion database through the same function the workflow uses. It needs a filled-in `.env`. Without credentials it prints `Error: Notion environment variables not set.` and reports the test as failed, which is what I saw on 11 December 2026.
- `test_rag.py` asks three questions about the indexed transcript through the retrieval chain. It needs Ollama with `llama3` and the index from `index_transcript.py`. Without an index it stops with `Error: Vector store not found or is empty at ./vector_store`, as it did in my run.

I did not run either script against live services for this release; the offline check covers the workflow's code paths.

## Project layout

```
config.py                  model name and paths
index_transcript.py        builds the Chroma index from the transcript
graph_state.py             the shared state of the workflow
graph_nodes.py             the four stages
tools/notion.py            the Notion request and the task schema
main.py                    builds the workflow and runs it once
server.py, client.py       HTTP service and a client for it
test_notion_tool.py        sends one test task to Notion
test_rag.py                three questions through the retrieval chain
examples/offline_check.py  offline check with simulated model replies
transcripts/               sample transcript (fictional)
docs/                      project report (PDF and Word) and README images
```

The notebook contains the same code with my explanations and three captures of tasks filed in a test Notion database.

## Limitations

- The extraction stage returns at most one task per transcript, although the publication stage can loop over a list. A meeting with several tasks files only one.
- A well-formed record can still name the wrong task or the wrong person. I have no measured accuracy for the summaries or the extracted tasks, and no runtime measurements with the real model.
- There is no check for tasks that were already filed.
- `transcripts/sample_meeting.txt` holds the transcript inside a JSON object, and the code reads the file as plain text, so the braces and the key are part of what the model sees.
- `main.py` ends by pointing to LangSmith, but a trace exists only if LangSmith tracing is configured through its environment variables.

## Report

[Project report (PDF)](docs/Meeting%20Transcript%20Analysis%20-%20Project%20Report.pdf) · [Word version](docs/Meeting%20Transcript%20Analysis%20-%20Project%20Report.docx)

## License

This project is released under the MIT License. See [LICENSE](LICENSE).

---

Reza Barzegar, B.Sc. student in Mechanical Engineering, Sharif University of Technology
