from pathlib import Path


def load_document(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        return f.read()


def chunk_document(text, chunk_size=500, overlap=100):
    words = text.split()
    chunks = []
    
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk_text = ' '.join(words[start:end])
        
        chunks.append(chunk_text)
        start = end - overlap
    
    return chunks


def process_uploaded_file(file_path, chunk_size=500):
    text = load_document(file_path)
    chunks = chunk_document(text, chunk_size)
    
    return {
        'filename': Path(file_path).name,
        'chunks': chunks,
        'total_chunks': len(chunks),
        'chunk_size': chunk_size
    }


def get_document_stats(processed_docs):
    total_docs = len(processed_docs)
    total_chunks = sum(doc['total_chunks'] for doc in processed_docs)
    
    return {
        'documents': total_docs,
        'chunks': total_chunks
    }
