from pathlib import Path

from langchain_core.documents import Document


def load_pdf_chunks(
    pdf_path: Path,
    chunk_size: int = 1000,
    chunk_overlap: int = 100,
) -> list[Document]: # it returns a list of Document objects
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

    for page in pages:
        page_number = page.metadata.get("page", 0)

        if not isinstance(page_number, int) or page_number < 0:
            raise ValueError(f"Invalid page information in PDF: {pdf_path.name}")
        
        page.metadata["source"] = pdf_path.name
        page.metadata["page_number"] = page_number + 1

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(pages)
    if not chunks:
        raise ValueError(f"No text chunks could be created from PDF: {pdf_path.name}")
    return chunks
