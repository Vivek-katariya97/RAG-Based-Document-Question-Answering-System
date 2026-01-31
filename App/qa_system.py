from document_processor import chunk_document
from embeddings import DocumentEmbedder, SimilaritySearch
from llm_integration import generate_answer, format_answer_with_sources


class QASystem:
    
    def __init__(self, chunk_size=500, top_k=3):
        self.chunk_size = chunk_size
        self.top_k = top_k
        self.embedder = DocumentEmbedder()
        self.search = None
        self.documents = []
    
    def add_document(self, text, filename="document"):
        chunks = chunk_document(text, chunk_size=self.chunk_size)
        
        self.documents.append({
            'filename': filename,
            'chunks': chunks
        })
        
        all_chunks = []
        for doc in self.documents:
            all_chunks.extend(doc['chunks'])
        
        self.embedder.create_embeddings(all_chunks)
        self.search = SimilaritySearch(self.embedder)
        
        return len(chunks)
    
    def ask(self, question):
        if not self.search:
            return {
                'answer': 'No documents loaded. Please upload documents first.',
                'sources': []
            }
        
        results = self.search.search(question, top_k=self.top_k)
        
        if not results:
            return {
                'answer': 'No relevant information found in the documents.',
                'sources': []
            }
        
        answer = generate_answer(question, results)
        formatted = format_answer_with_sources(answer, results)
        
        return {
            'answer': formatted,
            'sources': results,
            'confidence': self.search.get_top_score(results)
        }
    
    def update_chunk_size(self, new_size):
        self.chunk_size = new_size
        
        all_chunks = []
        for doc in self.documents:
            text = ' '.join(doc['chunks'])
            doc['chunks'] = chunk_document(text, chunk_size=new_size)
            all_chunks.extend(doc['chunks'])
        
        if all_chunks:
            self.embedder.create_embeddings(all_chunks)
            self.search = SimilaritySearch(self.embedder)
    
    def get_stats(self):
        total_chunks = sum(len(doc['chunks']) for doc in self.documents)
        
        return {
            'documents': len(self.documents),
            'chunks': total_chunks,
            'chunk_size': self.chunk_size
        }
