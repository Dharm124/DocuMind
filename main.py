import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI

# python -m uvicorn web_app:app --host 127.0.0.1 --port 8000

from vector_index import IndexUpdate, load_or_update_index

load_dotenv()


@dataclass
class RAGResources:
    vector_store: Any
    chunks: list[Document]
    bm25: Any
    reranker: Any = None


_CITATION_PATTERN = re.compile(
    r"\[Source:\s*(?P<source>[^\]]+?\.pdf)\s*,\s*PDF page:\s*(?P<page>\d+)\]",
    re.IGNORECASE,
)


_resource_lock = threading.RLock()
_resources: RAGResources | None = None
_embeddings: Any = None
_embeddings_model_name: str | None = None
_llm: Any = None


def _chunk_key(document: Document) -> tuple[str, int, str]:
    return (
        document.metadata.get("source", ""),
        document.metadata.get("page_number", 0),
        document.page_content,
    )


def reciprocal_rank_fusion(
    dense_results: list[Document],
    keyword_results: list[Document],
    top_k: int = 4,
    rrf_constant: int = 60,
) -> list[Document]:
    """Combine two ranked document lists, giving high ranks more weight."""
    scores: dict[tuple[str, int, str], float] = {}
    documents: dict[tuple[str, int, str], Document] = {}

    for ranked_results in (dense_results, keyword_results):
        for rank, document in enumerate(ranked_results, start=1):
            key = _chunk_key(document)
            scores[key] = scores.get(key, 0.0) + 1 / (rrf_constant + rank)
            documents[key] = document

    ranked_keys = sorted(scores, key=scores.get, reverse=True)
    return [documents[key] for key in ranked_keys[:top_k]]


def hybrid_search(
    question: str,
    chunks: list[Document],
    vector_store: Any,
    bm25: Any,
    top_k: int = 4,
    candidate_count: int = 20,
    *,
    reranker: Any = None,
) -> list[Document]:
    """Retrieve with FAISS and BM25, fuse ranks, then optionally rerank."""
    dense_results = vector_store.similarity_search(question, k=candidate_count)
    query_tokens = re.findall(r"\w+", question.casefold())
    keyword_scores = bm25.get_scores(query_tokens)
    keyword_indices = sorted(
        range(len(chunks)),
        key=lambda index: keyword_scores[index],
        reverse=True,
    )[:candidate_count]
    keyword_results = [chunks[index] for index in keyword_indices]

    candidates = reciprocal_rank_fusion(
        dense_results,
        keyword_results,
        top_k=max(top_k, candidate_count),
    )
    if not candidates:
        return []
    if reranker is None:
        return candidates[:top_k]
    return reranker.compress_documents(candidates, question)[:top_k]


def expand_adjacent_chunks(
    selected_documents: list[Document],
    all_chunks: list[Document],
    neighbor_window: int = 2,
    max_context_chunks: int = 12,
) -> list[Document]:
    """Include nearby chunks from the same PDF, within a bounded context."""
    chunks_by_position = {
        (document.metadata.get("document_id"), document.metadata.get("chunk_index")):
        document
        for document in all_chunks
        if document.metadata.get("document_id") is not None
        and isinstance(document.metadata.get("chunk_index"), int)
    }

    expanded: list[Document] = []
    seen: set[tuple[Any, ...]] = set()

    def add_once(document: Document) -> None:
        if len(expanded) >= max_context_chunks:
            return
        chunk_id = document.metadata.get("chunk_id")
        identity = (
            ("chunk_id", chunk_id)
            if chunk_id is not None
            else ("content", *_chunk_key(document))
        )
        if identity not in seen:
            expanded.append(document)
            seen.add(identity)

    for selected in selected_documents:
        add_once(selected)

    for selected in selected_documents:
        if len(expanded) >= max_context_chunks:
            break
        document_id = selected.metadata.get("document_id")
        chunk_index = selected.metadata.get("chunk_index")
        if document_id is None or not isinstance(chunk_index, int):
            continue

        offsets = sorted(
            (offset for offset in range(-neighbor_window, neighbor_window + 1) if offset),
            key=abs,
        )
        for offset in offsets:
            neighbor = chunks_by_position.get((document_id, chunk_index + offset))
            if neighbor is not None:
                add_once(neighbor)
                if len(expanded) >= max_context_chunks:
                    break

    return expanded


def _get_reranker() -> Any:
    enabled = os.getenv("ENABLE_COHERE_RERANKING", "false").strip().casefold()
    if enabled not in {"true", "false"}:
        raise ValueError("ENABLE_COHERE_RERANKING must be 'true' or 'false'.")
    if enabled == "false":
        return None

    api_key = os.getenv("COHERE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Cohere reranking is enabled, but COHERE_API_KEY is not configured."
        )

    from langchain_cohere import CohereRerank

    return CohereRerank(
        model=os.getenv("COHERE_RERANK_MODEL", "rerank-v3.5"),
        top_n=20,
        cohere_api_key=api_key,
    )


def refresh_document_index() -> IndexUpdate:
    """Load the saved index and incorporate new, changed, or removed PDFs."""
    global _embeddings, _embeddings_model_name, _resources

    from langchain_huggingface import HuggingFaceEmbeddings
    from rank_bm25 import BM25Okapi

    with _resource_lock:
        data_dir = Path(os.getenv("DATA_DIR", "Data"))
        vector_dir = Path(os.getenv("VECTOR_STORE_DIR", "faiss_index"))
        embedding_model = os.getenv("EMBEDDING_MODEL")

        if _embeddings is None or _embeddings_model_name != embedding_model:
            _embeddings = HuggingFaceEmbeddings(
                model_name=embedding_model,
                model_kwargs={"device": "cpu"},
            )
            _embeddings_model_name = embedding_model

        vector_store, chunks, update = load_or_update_index(
            data_dir,
            vector_dir,
            _embeddings,
            embedding_model=embedding_model,
            chunk_size=int(os.getenv("CHUNK_SIZE", "1300")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "200")),
        )
        if not chunks:
            raise FileNotFoundError(f"No readable PDF chunks found in {data_dir.resolve()}")

        tokenized_chunks = [
            re.findall(r"\w+", chunk.page_content.casefold())
            for chunk in chunks
        ]
        _resources = RAGResources(
            vector_store=vector_store,
            chunks=chunks,
            bm25=BM25Okapi(tokenized_chunks),
            reranker=_get_reranker(),
        )
        return update


def _get_resources() -> RAGResources:
    if _resources is None:
        refresh_document_index()
    if _resources is None:
        raise RuntimeError("The RAG index could not be initialized.")
    return _resources


def _get_llm() -> Any:
    global _llm
    if _llm is None:
        _llm = ChatOpenAI(
            model=os.getenv("MODEL", "auto:fast"),
            api_key=os.getenv("API_KEY"),
            base_url=os.getenv("BASE_URL"),
            temperature=0,
        )
    return _llm


def answer_question(
    question: str,
    retrieved_documents: list[Document] | None = None,
) -> str:
    """Answer using the cached FAISS and BM25 indexes."""
    from langchain_core.prompts import PromptTemplate

    question = question.strip()
    if not question:
        raise ValueError("Question cannot be empty.")

    if retrieved_documents is None:
        with _resource_lock:
            resources = _get_resources()
            retrieved_documents = hybrid_search(
                question,
                resources.chunks,
                resources.vector_store,
                resources.bm25,
                reranker=resources.reranker,
            )
            retrieved_documents = expand_adjacent_chunks(
                retrieved_documents,
                resources.chunks,
            )

    if not retrieved_documents:
        return "I don't know."

    context_parts = []
    for document in retrieved_documents:
        page_numbers = document.metadata.get(
            "page_numbers",
            [document.metadata["page_number"]],
        )
        context_parts.append(
            f"Source: {document.metadata['source']}\n"
            f"PDF pages: {', '.join(map(str, page_numbers))}\n"
            f"{document.page_content}"
        )
    context = "\n\n".join(context_parts)
    prompt = PromptTemplate.from_template(
        "Answer using only the context below. If the answer is not there, say "
        "\"I don't know.\" Cite each factual claim using this exact format: "
        "[Source: filename.pdf, PDF page: N]. Use only page numbers shown in "
        "the context. Do not cite printed page labels as PDF page numbers.\n\n"
        "Context:\n{context}\n\nQuestion: {question}"
    )
    response = (prompt | _get_llm()).invoke(
        {"context": context, "question": question}
    )
    answer = str(response.content)
    citation_check = validate_citations(answer, retrieved_documents)
    if citation_check["status"] in {"missing", "invalid"}:
        answer += (
            "\n\nWarning: Citation validation could not match all citations "
            "to retrieved PDF pages. Verify the cited evidence before relying "
            "on this answer."
        )
    return answer


def validate_citations(
    answer: str,
    retrieved_documents: list[Document],
) -> dict[str, Any]:
    """Check that cited PDF pages were present in the retrieved context."""
    if answer.strip().casefold() == "i don't know.":
        return {"status": "not_applicable", "citations": [], "invalid": []}

    available_pages = {
        (
            Path(str(document.metadata.get("source", ""))).name.casefold(),
            page_number,
        )
        for document in retrieved_documents
        for page_number in document.metadata.get(
            "page_numbers",
            [document.metadata.get("page_number")],
        )
        if isinstance(page_number, int)
    }
    citations = [
        {
            "file": Path(match.group("source")).name,
            "page": int(match.group("page")),
        }
        for match in _CITATION_PATTERN.finditer(answer)
    ]
    invalid = [
        citation
        for citation in citations
        if (
            citation["file"].casefold(),
            citation["page"],
        )
        not in available_pages
    ]
    status = "missing" if not citations else ("invalid" if invalid else "valid")
    return {"status": status, "citations": citations, "invalid": invalid}


def main() -> None:
    question = input("Enter your question: ").strip()
    answer = answer_question(question)
    print("\nAnswer:\n")
    print(answer)


if __name__ == "__main__":
    main()
