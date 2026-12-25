from pathlib import Path

from langchain_core.documents import Document

CHUNKING_STRATEGY = "cross-page-recursive-v2"


def load_pdf_chunks(
    pdf_path: Path,
    chunk_size: int = 1300,
    chunk_overlap: int = 200,
) -> list[Document]:
    """Read one PDF, check it has text, and return page-aware text chunks."""
    from langchain_community.document_loaders import PyPDFLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    pdf_path = pdf_path.expanduser().resolve()

    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    
    if pdf_path.suffix.casefold() != ".pdf":
        raise ValueError(f"Expected a PDF file: {pdf_path.name}")

    if chunk_size <= 0 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("Chunk size must be positive and overlap must be smaller than chunk size.")

    pages = PyPDFLoader(str(pdf_path)).load()

    if not pages or not any(page.page_content.strip() for page in pages):
        raise ValueError(f"No readable text found in PDF: {pdf_path.name}")

    page_spans: list[tuple[int, int, int]] = []
    page_texts: list[str] = []
    text_length = 0
    for page in pages:
        page_number = page.metadata.get("page", 0)

        if not isinstance(page_number, int) or page_number < 0:
            raise ValueError(f"Invalid page information in PDF: {pdf_path.name}")

        page_text = page.page_content
        if not page_text.strip():
            continue
        if page_texts:
            page_texts.append("\n")
            text_length += 1
        page_start = text_length
        page_texts.append(page_text)
        text_length += len(page_text)
        page_spans.append((page_start, text_length, page_number + 1))

    combined_text = "".join(page_texts)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", " ", ""],
        add_start_index=True,
    )
    chunks = splitter.create_documents([combined_text])
    if not chunks:
        raise ValueError(f"No text chunks could be created from PDF: {pdf_path.name}")

    for chunk in chunks:
        start = chunk.metadata.get("start_index")
        if not isinstance(start, int):
            raise RuntimeError("The text splitter did not return a chunk start position.")
        end = start + len(chunk.page_content)
        page_numbers = [
            page_number
            for page_start, page_end, page_number in page_spans
            if start < page_end and end > page_start
        ]
        if not page_numbers:
            raise RuntimeError(f"Could not map a text chunk to a PDF page: {pdf_path.name}")
        chunk.metadata.pop("start_index", None)
        chunk.metadata.update(
            {
                "source": pdf_path.name,
                "page_number": page_numbers[0],
                "page_numbers": page_numbers,
            }
        )

    return chunks
