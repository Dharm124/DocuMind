import os
import re
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document

from vector_index import load_or_update_index

load_dotenv()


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


def hybrid_search(question, chunks, vector_store, bm25, top_k=4, candidate_count=10):
    """Retrieve with FAISS and BM25, then combine their rankings with RRF."""
    dense_results = vector_store.similarity_search(question, k=candidate_count)

    query_tokens = re.findall(r"\w+", question.casefold())
    # here we tokenize the question

    keyword_scores = bm25.get_scores(query_tokens)
    keyword_indices = sorted(
        range(len(chunks)),
        key=lambda index: keyword_scores[index],
        reverse=True,
    )[:candidate_count]
    # BM25 works on TFIDF :

    keyword_results = [chunks[index] for index in keyword_indices]

    return reciprocal_rank_fusion(dense_results, keyword_results, top_k=top_k)


def answer_question(question: str) -> str:
    """Reuse the saved FAISS index and answer a question with hybrid retrieval."""
    from langchain_core.prompts import PromptTemplate
    from langchain_huggingface import HuggingFaceEmbeddings
    from rank_bm25 import BM25Okapi

    data_dir = Path(os.getenv("DATA_DIR", "Data"))
    vector_dir = Path(os.getenv("VECTOR_STORE_DIR", "faiss_index"))
    embedding_model = os.getenv("EMBEDDING_MODEL")
    embeddings = HuggingFaceEmbeddings(
        model_name=embedding_model,
        model_kwargs={"device": "cpu"},
    )
    vector_store, chunks, update = load_or_update_index(
        data_dir,
        vector_dir,
        embeddings,
        embedding_model=embedding_model,
        chunk_size=int(os.getenv("CHUNK_SIZE", "1000")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "100")),
    )
    if update.reused_existing_index:
        print("Using the existing FAISS index; existing documents were not re-embedded.")
    if update.added or update.updated or update.removed:
        print(
            "Index updated: "
            f"{update.added} added, {update.updated} updated, "
            f"{update.removed} removed, {update.unchanged} unchanged."
        )
    if not chunks:
        return "No PDF chunks are available. Add a readable PDF to the data folder."

    tokenized_chunks = [
        re.findall(r"\w+", chunk.page_content.casefold())
        for chunk in chunks
    ]
    bm25 = BM25Okapi(tokenized_chunks)
    matches = hybrid_search(question, chunks, vector_store, bm25)
    if not matches:
        return "I don't know."

    context = "\n\n".join(
        f"Source: {doc.metadata['source']}\n"
        f"Page: {doc.metadata['page_number']}\n"
        f"{doc.page_content}"
        for doc in matches
    )
    prompt = PromptTemplate.from_template(
        "Answer using only the context below. If the answer is not there, say "
        "\"I don't know.\" Cite the source and page for each part.\n\n"
        "Context:\n{context}\n\nQuestion: {question}"
    )
    llm = ChatOpenAI(
        model=os.getenv("MODEL", "auto:fast"),
        api_key=os.getenv("API_KEY"),
        base_url=os.getenv("BASE_URL"),
        temperature=0,
    )
    response = (prompt | llm).invoke({"context": context, "question": question})
    return str(response.content)


def main() -> None:
    question = input("Enter your question: ").strip()
    answer = answer_question(question)
    print("\nAnswer:\n")
    print(answer)


if __name__ == "__main__":
    main()
    