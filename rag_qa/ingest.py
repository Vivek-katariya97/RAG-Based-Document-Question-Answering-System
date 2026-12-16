"""Load PDF / text files and split them into overlapping chunks."""

from io import BytesIO
from pathlib import Path
from typing import Iterable, List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


def load_bytes(filename: str, data: bytes) -> List[Document]:
    """Turn an uploaded file into Documents (one per PDF page, one per text file)."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{ext}'. Use one of: {sorted(SUPPORTED_EXTENSIONS)}")

    if ext == ".pdf":
        reader = PdfReader(BytesIO(data))
        return [
            Document(page_content=text, metadata={"source": filename, "page": i + 1})
            for i, page in enumerate(reader.pages)
            if (text := (page.extract_text() or "").strip())
        ]

    text = data.decode("utf-8", errors="ignore").strip()
    return [Document(page_content=text, metadata={"source": filename})] if text else []


def load_path(path: str | Path) -> List[Document]:
    path = Path(path)
    return load_bytes(path.name, path.read_bytes())


def load_directory(directory: str | Path) -> List[Document]:
    docs: List[Document] = []
    for path in sorted(Path(directory).iterdir()):
        if path.suffix.lower() in SUPPORTED_EXTENSIONS:
            docs.extend(load_path(path))
    return docs


def split_documents(docs: Iterable[Document], chunk_size: int, chunk_overlap: int) -> List[Document]:
    """Split on paragraph, then sentence, then word boundaries, keeping source metadata."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )
    chunks = splitter.split_documents(list(docs))
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i
    return chunks
