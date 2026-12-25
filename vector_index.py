import hashlib
import json
import os
import shutil
import tempfile
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from ingest import CHUNKING_STRATEGY, load_pdf_chunks

MANIFEST_NAME = "manifest.json"
MANIFEST_VERSION = 1


@dataclass
class IndexUpdate:
    added: int = 0
    updated: int = 0
    unchanged: int = 0
    removed: int = 0
    reused_existing_index: bool = False


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _document_id(source: str) -> str:
    return hashlib.sha256(source.casefold().encode("utf-8")).hexdigest()


def _chunk_id(document_id: str, position: int, document: Document) -> str:
    value = (
        f"{document_id}\0{position}\0"
        f"{document.metadata.get('page_number', 0)}\0{document.page_content}"
    )
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _faiss_path(path: Path) -> str | None:
    try:
        native_path = os.path.relpath(path.resolve(), Path.cwd())
    except ValueError:
        native_path = str(path.resolve())

    if os.name == "nt":
        try:
            native_path.encode("mbcs")
        except UnicodeEncodeError:
            return None
    return native_path


def _load_faiss(vector_dir: Path, embeddings: Any) -> Any:
    from langchain_community.vectorstores import FAISS

    native_path = _faiss_path(vector_dir)
    if native_path is not None:
        return FAISS.load_local(
            native_path,
            embeddings,
            allow_dangerous_deserialization=True,
        )

    with tempfile.TemporaryDirectory(prefix=".docurag-faiss-", dir=Path.cwd()) as temp_dir:
        for name in ("index.faiss", "index.pkl"):
            shutil.copy2(vector_dir / name, Path(temp_dir) / name)
        relative_temp_path = os.path.relpath(temp_dir, Path.cwd())
        return FAISS.load_local(
            relative_temp_path,
            embeddings,
            allow_dangerous_deserialization=True,
        )


def _save_faiss(vector_store: Any, vector_dir: Path) -> None:
    vector_dir.mkdir(parents=True, exist_ok=True)
    native_path = _faiss_path(vector_dir)
    if native_path is not None:
        vector_store.save_local(native_path)
        return

    with tempfile.TemporaryDirectory(prefix=".docurag-faiss-", dir=Path.cwd()) as temp_dir:
        relative_temp_path = os.path.relpath(temp_dir, Path.cwd())
        vector_store.save_local(relative_temp_path)
        for name in ("index.faiss", "index.pkl"):
            shutil.copy2(Path(temp_dir) / name, vector_dir / name)


def _read_manifest(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as file:
            manifest = json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not read the FAISS manifest: {path}") from exc

    if (
        manifest.get("version") != MANIFEST_VERSION
        or not isinstance(manifest.get("documents"), dict)
    ):
        raise RuntimeError(f"The FAISS manifest has an unsupported format: {path}")
    return manifest


def _write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        delete=False,
    ) as file:
        temp_path = Path(file.name)
        json.dump(manifest, file, ensure_ascii=False, indent=2)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temp_path, path)


def _index_documents(vector_store: Any) -> list[tuple[str, Document]]:
    return [
        (vector_store.index_to_docstore_id[index], vector_store.docstore._dict[
            vector_store.index_to_docstore_id[index]
        ])
        for index in sorted(vector_store.index_to_docstore_id)
    ]


def _prepare_chunks(
    source: str,
    chunks: list[Document],
    content_hash: str,
) -> tuple[list[Document], list[str]]:
    document_id = _document_id(source)
    chunk_ids = []
    for position, chunk in enumerate(chunks):
        chunk_id = _chunk_id(document_id, position, chunk)
        chunk.metadata.update(
            {
                "source": source,
                "document_id": document_id,
                "document_hash": content_hash,
                "chunk_id": chunk_id,
                "chunk_index": position,
            }
        )
        chunk_ids.append(chunk_id)
    return chunks, chunk_ids


def _migrate_existing_index(
    vector_store: Any,
    pdf_paths: list[Path],
    data_dir: Path,
    chunk_size: int,
    chunk_overlap: int,
) -> dict[str, Any] | None:
    """Adopt a legacy FAISS index if its chunks exactly match the current PDFs."""
    indexed = _index_documents(vector_store)
    legacy_by_chunk: dict[tuple[str, int, str], deque[str]] = defaultdict(deque)
    for vector_id, document in indexed:
        source = Path(str(document.metadata.get("source", ""))).name
        page_number = document.metadata.get("page", 0) + 1
        legacy_by_chunk[(source, page_number, document.page_content)].append(vector_id)

    documents: dict[str, Any] = {}
    seen_ids: set[str] = set()
    for pdf_path in pdf_paths:
        source = pdf_path.relative_to(data_dir).as_posix()
        content_hash = _file_hash(pdf_path)
        chunks = load_pdf_chunks(
            pdf_path,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        document_id = _document_id(source)
        chunk_ids = []
        for position, chunk in enumerate(chunks):
            key = (source, chunk.metadata["page_number"], chunk.page_content)
            matching_ids = legacy_by_chunk.get(key)
            if not matching_ids:
                return None
            vector_id = matching_ids.popleft()
            seen_ids.add(vector_id)
            chunk.metadata.update(
                {
                    "source": source,
                    "document_id": document_id,
                    "document_hash": content_hash,
                    "chunk_id": vector_id,
                    "chunk_index": position,
                }
            )
            vector_store.docstore._dict[vector_id] = chunk
            chunk_ids.append(vector_id)
        documents[source] = {
            "hash": content_hash,
            "chunk_ids": chunk_ids,
        }

    if len(seen_ids) != len(indexed) or any(legacy_by_chunk.values()):
        return None

    return {
        "version": MANIFEST_VERSION,
        "settings": {
            "embedding_model": None,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
        },
        "documents": documents,
    }


def load_or_update_index(
    data_dir: Path,
    vector_dir: Path,
    embeddings: Any,
    *,
    embedding_model: str | None,
    chunk_size: int = 1300,
    chunk_overlap: int = 200,
) -> tuple[Any, list[Document], IndexUpdate]:
    """Load the saved FAISS index and embed only new or changed PDF chunks."""
    from langchain_community.vectorstores import FAISS

    data_dir = data_dir.expanduser().resolve()
    vector_dir = vector_dir.expanduser().resolve()
    if not data_dir.is_dir():
        raise FileNotFoundError(f"PDF directory not found: {data_dir}")
    if chunk_size <= 0 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("Chunk size must be positive and overlap must be smaller than chunk size.")

    pdf_paths = sorted(
        (path for path in data_dir.glob("*.pdf") if path.is_file()),
        key=lambda path: path.name.casefold(),
    )

    manifest_path = vector_dir / MANIFEST_NAME
    manifest = _read_manifest(manifest_path)
    index_exists = (vector_dir / "index.faiss").is_file() and (vector_dir / "index.pkl").is_file()
    if (vector_dir / "index.faiss").exists() != (vector_dir / "index.pkl").exists():
        raise RuntimeError(f"Incomplete FAISS index in {vector_dir}")
    if not pdf_paths and not index_exists:
        raise FileNotFoundError(f"No PDF files found in {data_dir}")

    update = IndexUpdate()
    settings = {
        "embedding_model": embedding_model,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "chunking_strategy": CHUNKING_STRATEGY,
    }
    rebuild = manifest is not None and manifest.get("settings") != settings

    if index_exists:
        vector_store = _load_faiss(vector_dir, embeddings)
        if manifest is None:
            manifest = _migrate_existing_index(
                vector_store,
                pdf_paths,
                data_dir,
                chunk_size,
                chunk_overlap,
            )
            if manifest is None:
                rebuild = True
            else:
                manifest["settings"] = settings
                update.reused_existing_index = True
    else:
        vector_store = None
        rebuild = True

    if rebuild:
        all_chunks: list[Document] = []
        documents: dict[str, Any] = {}
        for pdf_path in pdf_paths:
            source = pdf_path.relative_to(data_dir).as_posix()
            content_hash = _file_hash(pdf_path)
            chunks = load_pdf_chunks(
                pdf_path,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            chunks, chunk_ids = _prepare_chunks(source, chunks, content_hash)
            all_chunks.extend(chunks)
            documents[source] = {"hash": content_hash, "chunk_ids": chunk_ids}

        if not all_chunks:
            raise FileNotFoundError(f"No readable PDF chunks found in {data_dir}")
        vector_store = FAISS.from_documents(
            all_chunks,
            embeddings,
            ids=[
                chunk.metadata["chunk_id"]
                for chunk in all_chunks
            ],
        )
        update.added = len(pdf_paths)
        manifest = {
            "version": MANIFEST_VERSION,
            "settings": settings,
            "documents": documents,
        }
        _save_faiss(vector_store, vector_dir)
        _write_manifest(manifest_path, manifest)
    else:
        previous_documents = manifest["documents"]
        current_sources = {
            path.relative_to(data_dir).as_posix()
            for path in pdf_paths
        }
        removed_sources = set(previous_documents) - current_sources
        changed_paths: list[Path] = []
        for pdf_path in pdf_paths:
            source = pdf_path.relative_to(data_dir).as_posix()
            content_hash = _file_hash(pdf_path)
            previous = previous_documents.get(source)
            if previous is not None and previous.get("hash") == content_hash:
                update.unchanged += 1
            else:
                changed_paths.append(pdf_path)

        replacements: dict[str, tuple[list[Document], list[str], str]] = {}
        for pdf_path in changed_paths:
            source = pdf_path.relative_to(data_dir).as_posix()
            content_hash = _file_hash(pdf_path)
            chunks = load_pdf_chunks(
                pdf_path,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            chunks, chunk_ids = _prepare_chunks(source, chunks, content_hash)
            replacements[source] = (chunks, chunk_ids, content_hash)

        stale_ids = [
            chunk_id
            for source in set(replacements) | removed_sources
            for chunk_id in previous_documents.get(source, {}).get("chunk_ids", [])
        ]
        if stale_ids and vector_store.delete(ids=stale_ids) is False:
            raise RuntimeError("FAISS could not remove old chunks from the index")

        for source, (chunks, chunk_ids, content_hash) in replacements.items():
            vector_store.add_documents(chunks, ids=chunk_ids)
            if source in previous_documents:
                update.updated += 1
            else:
                update.added += 1

        for source in removed_sources:
            previous_documents.pop(source)
            update.removed += 1
        for source, (_, chunk_ids, content_hash) in replacements.items():
            previous_documents[source] = {
                "hash": content_hash,
                "chunk_ids": chunk_ids,
            }

        if stale_ids or replacements or update.reused_existing_index:
            manifest["settings"] = settings
            _save_faiss(vector_store, vector_dir)
            _write_manifest(manifest_path, manifest)

    chunks = [document for _, document in _index_documents(vector_store)]
    return vector_store, chunks, update
