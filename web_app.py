import logging
import os
import re
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ingest import load_pdf_chunks
from main import answer_question, refresh_document_index

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent
STATIC_DIR = ROOT_DIR / "static"
DATA_DIR = Path(os.getenv("DATA_DIR", "Data"))
MAX_UPLOAD_BYTES = 30 * 1024 * 1024

app = FastAPI(title="DocuRAG")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


def _update_response(update: Any) -> dict[str, Any]:
    return {
        "added": update.added,
        "updated": update.updated,
        "unchanged": update.unchanged,
        "removed": update.removed,
        "reused_existing_index": update.reused_existing_index,
    }


@app.get("/")
def home() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/documents")
def list_documents() -> dict[str, Any]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    names = sorted(
        path.name
        for path in DATA_DIR.glob("*.pdf")
        if path.is_file()
    )
    return {"documents": names, "count": len(names)}


def _answer_document_inventory_question(question: str) -> str | None:
    normalized = question.casefold().replace("'s", "s").replace("’s", "s")
    normalized = re.sub(r"[^a-z0-9]+", " ", normalized).strip()
    file_type = r"(?:pdfs?|documents?|docs?|files?)"
    if not re.search(rf"\b{file_type}\b", normalized):
        return None

    content_question = re.search(
        r"\b(?:about|mention(?:s|ed)?|discuss(?:es|ed)?|"
        r"cover(?:s|ed)?|explain(?:s|ed)?|describe(?:s|d)?|"
        r"related to|talk(?:s|ed)? about)\b",
        normalized,
    ) or re.search(
        rf"\b{file_type}\s+(?:that\s+)?contain(?:s|ed)?\b",
        normalized,
    )
    if content_question:
        return None

    asks_count = re.search(r"\b(?:how many|count|number of|total)\b", normalized)
    asks_list = re.search(r"\b(?:list|show|display|name)\b", normalized) or (
        re.search(r"\b(?:what|which)\b.*\b" + file_type + r"\b", normalized)
        and re.search(r"\b(?:have|uploaded|available|stored|there|in)\b", normalized)
    )
    if not asks_count and not asks_list:
        return None

    documents = list_documents()["documents"]
    count = len(documents)
    if count == 0:
        return "There are no PDF files in your document folder yet."
    if asks_list:
        rows = "\n".join(
            f"| {index} | {name} |"
            for index, name in enumerate(documents, start=1)
        )
        return (
            f"You have {count} PDF file(s):\n\n"
            "| # | PDF filename |\n"
            "|---:|---|\n"
            f"{rows}"
        )
    return f"You have {count} PDF file(s)."


@app.post("/api/documents")
def upload_documents(files: list[UploadFile] = File(...)) -> dict[str, Any]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    chunk_size = int(os.getenv("CHUNK_SIZE", "1300"))
    chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "200"))
    results: list[dict[str, str]] = []
    should_sync = False

    for upload in files:
        original_name = (upload.filename or "").replace("\\", "/")
        filename = PurePosixPath(original_name).name
        if not filename or filename in {".", ".."} or Path(filename).suffix.casefold() != ".pdf":
            results.append(
                {"name": filename or "unnamed file", "status": "rejected: choose a PDF file"}
            )
            continue

        contents = upload.file.read(MAX_UPLOAD_BYTES + 1)
        if len(contents) > MAX_UPLOAD_BYTES:
            results.append(
                {"name": filename, "status": "rejected: file exceeds the 30 MB limit"}
            )
            continue
        if b"%PDF-" not in contents[:1024]:
            results.append({"name": filename, "status": "rejected: invalid PDF file"})
            continue

        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix=".upload-",
                suffix=".pdf",
                dir=DATA_DIR,
                delete=False,
            ) as temporary_file:
                temporary_file.write(contents)
                temporary_path = Path(temporary_file.name)

            load_pdf_chunks(
                temporary_path,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        except Exception as exc:
            logger.warning("Rejected uploaded PDF %s: %s", filename, exc)
            results.append(
                {
                    "name": filename,
                    "status": "rejected: PDF could not be read or contains no extractable text",
                }
            )
            continue
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

        destination = DATA_DIR / filename
        if destination.exists():
            if destination.read_bytes() == contents:
                results.append({"name": filename, "status": "already uploaded"})
                should_sync = True
            else:
                results.append(
                    {
                        "name": filename,
                        "status": "rejected: a different PDF with this name already exists",
                    }
                )
            continue

        try:
            with destination.open("xb") as destination_file:
                destination_file.write(contents)
            should_sync = True
            results.append({"name": filename, "status": "saved"})
        except FileExistsError:
            results.append(
                {
                    "name": filename,
                    "status": "rejected: a file with this name already exists",
                }
            )

    update = None
    if should_sync:
        try:
            update = _update_response(refresh_document_index())
        except Exception as exc:
            logger.exception("PDFs were saved but index synchronization failed")
            raise HTTPException(
                status_code=500,
                detail=(
                    "The PDF was saved, but indexing failed. Use 'Sync PDF index' "
                    "to retry. Check the server log for details."
                ),
            ) from exc

    return {"files": results, "index_update": update}


@app.post("/api/index")
def sync_index() -> dict[str, Any]:
    try:
        update = refresh_document_index()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Could not synchronize PDF index")
        raise HTTPException(
            status_code=500,
            detail="Could not synchronize the PDF index. Check the server log.",
        ) from exc
    return {"index_update": _update_response(update)}


@app.post("/api/ask")
def ask_question(request: QuestionRequest) -> dict[str, str]:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question cannot be blank.")
    try:
        inventory_answer = _answer_document_inventory_question(question)
        if inventory_answer is not None:
            return {"answer": inventory_answer}
        return {"answer": answer_question(question)}
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Could not answer question")
        raise HTTPException(
            status_code=500,
            detail="Could not answer the question. Check the server log.",
        ) from exc
