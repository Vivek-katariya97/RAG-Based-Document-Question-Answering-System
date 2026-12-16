import pytest

from rag_qa.ingest import load_bytes, load_directory, split_documents


def make_pdf(pages):
    """Build a small real PDF in memory with one text line per page."""
    import io

    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    for text in pages:
        page = writer.add_blank_page(width=300, height=200)
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET".encode())
        page[NameObject("/Contents")] = writer._add_object(stream)
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})
        })
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def test_load_text_file():
    docs = load_bytes("notes.txt", b"hello world")
    assert len(docs) == 1
    assert docs[0].page_content == "hello world"
    assert docs[0].metadata == {"source": "notes.txt"}


def test_load_pdf_keeps_page_numbers():
    docs = load_bytes("report.pdf", make_pdf(["First page", "Second page"]))
    assert [d.metadata["page"] for d in docs] == [1, 2]
    assert "Second page" in docs[1].page_content


def test_empty_and_unsupported_files():
    assert load_bytes("empty.txt", b"   ") == []
    with pytest.raises(ValueError):
        load_bytes("image.png", b"...")


def test_load_directory_reads_sample_docs():
    docs = load_directory("sample_docs")
    assert len(docs) >= 2
    assert all(d.page_content for d in docs)


def test_split_respects_size_and_keeps_metadata(sample_docs):
    long_doc = sample_docs[0].model_copy(update={"page_content": "word " * 400})
    chunks = split_documents([long_doc], chunk_size=200, chunk_overlap=40)
    assert len(chunks) > 1
    assert all(len(c.page_content) <= 200 for c in chunks)
    assert all(c.metadata["source"] == "python.txt" for c in chunks)
    assert [c.metadata["chunk_id"] for c in chunks] == list(range(len(chunks)))


def test_split_rejects_bad_overlap(sample_docs):
    with pytest.raises(ValueError):
        split_documents(sample_docs, chunk_size=100, chunk_overlap=100)
