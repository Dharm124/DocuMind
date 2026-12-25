# DocuRAG

A local-first PDF question-answering project built with Python, FastAPI, FAISS,
BM25, and an OpenAI-compatible chat model endpoint. It searches PDF content
using both semantic vector search and keyword search, combines the rankings
with reciprocal rank fusion (RRF), and answers with PDF page citations.

## What it does

- Upload PDFs through a local browser UI or copy PDFs into the local `Data/`
  folder and synchronize the index.
- Incrementally updates the FAISS index when PDFs are added, changed, or
  removed; unchanged PDFs reuse their saved vectors.
- Uses FAISS vector search and BM25 keyword search together.
- Hybrid search works with FAISS and BM25 without Cohere. Cohere reranking is
  optional and off by default.
- Expands nearby chunks to help recover context split across chunk boundaries.
- Requests source and physical PDF page citations, then checks that cited
  file/page pairs were included in the retrieved context.

## Architecture

```mermaid
flowchart TD
    PDF[PDFs: upload or local Data folder] --> EXTRACT[Extract text and physical page numbers]
    EXTRACT --> CHUNK[Create page-aware chunks]
    CHUNK --> EMBED[Create embeddings]
    EMBED --> FAISS[(FAISS vector index)]
    CHUNK --> BM25[(BM25 keyword index)]

    QUESTION[User question] --> ROUTE{PDF count or list question?}
    ROUTE -- Yes --> FILES[Read current PDF filenames from Data]
    FILES --> ANSWER[Return answer in the web UI]
    ROUTE -- No --> DENSE[FAISS vector search]
    ROUTE -- No --> KEYWORD[BM25 keyword search]
    DENSE --> RRF[Merge results with reciprocal rank fusion]
    KEYWORD --> RRF
    RRF --> RERANK{Cohere enabled?}
    RERANK -- Yes --> COHERE[Optional Cohere reranking]
    RERANK -- No --> CONTEXT[Keep top results]
    COHERE --> CONTEXT
    CONTEXT --> EXPAND[Add nearby chunks; cap context at 12 chunks]
    EXPAND --> LLM[Generate answer with configured chat model]
    LLM --> CHECK[Check citation file and page references]
    CHECK --> ANSWER
```

Hybrid retrieval uses FAISS and BM25 together. Cohere reranking is optional
and disabled by default.

## Core files and folders

| File or folder | Purpose |
|---|---|
| `web_app.py` | FastAPI entry point: serves the app and handles PDF upload, document listing, index sync, and question requests. |
| `static/index.html` | Browser interface for uploading PDFs, viewing the local document list, and asking questions. |
| `ingest.py` | Reads PDF text and splits it into page-aware chunks with source and page metadata. |
| `vector_index.py` | Builds and updates the persistent FAISS index; hashes PDFs to detect added, changed, unchanged, and removed files. |
| `main.py` | RAG pipeline: FAISS + BM25 retrieval, RRF, optional Cohere reranking, nearby-chunk expansion, LLM answer generation, and citation checks. |
| `requirements.txt` | Python packages needed to install and run the app. |
| `.env.example` | Safe configuration template. Copy it to `.env` and add your own model settings and API key. |
| `Data/` | Local folder for PDFs. It is not included in GitHub; each user adds their own documents. |
| `faiss_index/` | Locally generated FAISS index and manifest. It is not included in GitHub. |

## Important privacy and project scope

This is a **single-user local application**, not a public multi-user service.
It has no sign-in or per-user data isolation. Run it on your own computer; do
not expose it directly to the public internet.

- Your PDFs are kept in your local `Data/` folder and are not included in this
  GitHub repository.
- The FAISS index is generated locally in `faiss_index/`.
- The app sends retrieved text to the chat model configured by `BASE_URL` (or
  the provider's default endpoint) when you ask a question. Check that
  provider's data and privacy terms before using sensitive documents.
- If Cohere reranking is enabled, candidate document text is also sent to
  Cohere for reranking.
- The API key in `.env` is used by the local server. Never commit it, paste it
  into a public issue, or share it in screenshots.

## Requirements

- Windows, macOS, or Linux
- Python 3.11 recommended
- A chat model API key for an OpenAI-compatible endpoint, or an
  OpenAI-compatible local model server
- Internet access the first time dependencies and the embedding model are
  downloaded

The application uses `ChatOpenAI` from LangChain. A provider must expose an
OpenAI-compatible chat API. Set `BASE_URL` when your provider or local model
server needs a custom endpoint. This project does not call Anthropic's native
API directly.

## Install and configure on Windows

Open PowerShell in the folder where you want the project:

```powershell
git clone https://github.com/Dharm124/DocuMind.git
Set-Location DocuMind

py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

New-Item -ItemType Directory -Force Data
Copy-Item .env.example .env
```

Open `.env` in a text editor. Replace `API_KEY` and `MODEL` with the values
from your OpenAI-compatible model provider. If that provider requires a custom
endpoint, uncomment and set `BASE_URL`. Do not leave placeholder values in
place. For example, the file should contain the real key only on your own
computer:

```dotenv
API_KEY=your_private_provider_key
MODEL=your_provider_model_id
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

`BASE_URL` is optional for the provider's default endpoint. `DATA_DIR`,
`VECTOR_STORE_DIR`, `CHUNK_SIZE`, and `CHUNK_OVERLAP` can usually be left at
their defaults. The first question may take longer because the embedding model
and PDF index are loaded or built.

### Using a local model

You can configure an OpenAI-compatible local model server by setting
`BASE_URL` to that server's endpoint and `MODEL` to its model identifier. The
exact values and whether an API key is required depend on the local server.
The model server must be running on the same computer or on a network endpoint
your app can reach.

## Add your PDFs

1. Put PDF files you are allowed to use in the project's `Data/` folder, or
   upload them through the app's **Upload PDFs** section.
2. The upload UI accepts PDF files up to 30 MiB each and checks that text can
   be extracted.
3. If you copied files into `Data/` manually, use **Sync PDFs in Data** in the
   UI, or call the sync endpoint:

   ```powershell
   Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/index" -Method Post
   ```

The first indexing run creates `faiss_index/`. Later syncs reuse vectors for
unchanged PDFs and update the index for new, changed, or removed PDFs. The
default chunk size is 1300 characters with 200 characters of overlap. Chunks
can span physical PDF pages so citations retain page information.

## Run the application

From the project directory, with the virtual environment activated:

```powershell
python -m uvicorn web_app:app --host 127.0.0.1 --port 8000
```

Keep that terminal open, then visit:

- App: <http://127.0.0.1:8000>
- API documentation: <http://127.0.0.1:8000/docs>

The `127.0.0.1` host keeps the server available only on your computer. If port
8000 is already in use, choose another port, for example `--port 8001`, and
open `http://127.0.0.1:8001`.

The app also has these API endpoints:

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/documents` | List local PDF filenames and count |
| `POST` | `/api/documents` | Upload one or more PDFs |
| `POST` | `/api/index` | Synchronize PDFs in `Data/` with the index |
| `POST` | `/api/ask` | Ask a question about the documents |

Example question request in PowerShell:

```powershell
$body = @{ question = "What does the document say about risk?" } | ConvertTo-Json
Invoke-RestMethod `
  -Uri "http://127.0.0.1:8000/api/ask" `
  -Method Post `
  -ContentType "application/json" `
  -Body $body
```

## Optional Cohere reranking

You do not need a Cohere account or API key to use the normal FAISS + BM25
hybrid search. Cohere is used only for the optional reranking step.

Reranking adds a Cohere API request after hybrid retrieval, so it may add
latency and provider charges. It is disabled by default. To enable it, set
these values in your local `.env`:

```dotenv
ENABLE_COHERE_RERANKING=true
COHERE_API_KEY=your_private_cohere_key
COHERE_RERANK_MODEL=rerank-v3.5
```

Restart FastAPI after changing `.env`. Keep the Cohere key private. If
reranking is enabled but the key is missing, the app reports a configuration
error rather than silently continuing.

## Tests and evaluation

The minimal GitHub version described in this README does not include the
`tests/` or `evaluation/` folders. They are development tools and are not
required to install or run the application. Consequently, the commands for
running tests or the evaluation dataset are not available after cloning this
minimal version.

## What citations do and do not verify

The app checks whether a cited filename and physical PDF page appeared in the
retrieved context. This is a structural check; it does **not** prove that the
page semantically supports every claim. Verify important claims against the
PDF itself. Printed page labels can differ from physical PDF page numbers.

The standard text extraction path may not read scanned pages, figures, or
image-only tables. Questions that depend on those may need OCR or a vision
workflow.

## Files and GitHub

The following local data and generated files are intentionally excluded by
`.gitignore`:

- `.env` — private model API keys and local settings
- `Data/` — your PDFs
- `faiss_index/` — generated local search index
- `__pycache__/` and `*.pyc` — Python cache
- `.copilot-azure/` — local tooling session data

Commit `.env.example`, not `.env`. Before pushing, inspect the staged files
with `git status --short` and `git diff --cached --name-only`. Do not publish
PDFs or private project data unless you have permission to share them. The
`tests/` and `evaluation/` folders are also intentionally omitted from this
minimal upload.

## Troubleshooting

- **Cannot connect to `127.0.0.1:8000`:** Start Uvicorn and leave its terminal
  running. Confirm the port in the URL matches the `--port` argument.
- **No PDFs found:** Create `Data/`, add readable PDFs, and use **Sync PDFs in
  Data**.
- **Model authentication or model-not-found error:** Check `API_KEY`, `MODEL`,
  and, if required, `BASE_URL` in `.env`. Restart the server after changes.
- **Embedding model download or initialization is slow:** The embedding model
  may download on first use; allow it to finish and check your internet
  connection.
- **Cohere configuration error:** Keep `ENABLE_COHERE_RERANKING=false`, or set
  a valid `COHERE_API_KEY` before enabling reranking.
- **Changed chunk settings:** Synchronize the index. If the indexing strategy
  or settings changed, the app may need to rebuild and re-embed the PDFs.

## Current limitations

- Local, single-user use only; no accounts or per-user data isolation.
- No OCR for scanned/image-only PDF content.
- Cohere reranking is optional and disabled unless configured.
- Full-corpus summaries require a separate workflow; normal question answering
  uses retrieved chunks, not every page in every PDF.