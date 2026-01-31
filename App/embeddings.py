from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


class DocumentEmbedder:
    
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            max_features=1000,
            stop_words='english',
            ngram_range=(1, 2)
        )
        self.embeddings = None
        self.chunks = []
    
    def create_embeddings(self, chunks):
        self.chunks = chunks
        self.embeddings = self.vectorizer.fit_transform(chunks)
        return self.embeddings
    
    def get_embedding(self, text):
        return self.vectorizer.transform([text])
    
    def update_embeddings(self, new_chunks):
        self.chunks.extend(new_chunks)
        self.embeddings = self.vectorizer.fit_transform(self.chunks)


class SimilaritySearch:
    
    def __init__(self, embedder):
        self.embedder = embedder
    
    def search(self, query, top_k=3, threshold=0.1):
        query_embedding = self.embedder.get_embedding(query)
        
        similarities = cosine_similarity(
            query_embedding,
            self.embedder.embeddings
        )[0]
        
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            score = similarities[idx]
            if score >= threshold:
                results.append({
                    'text': self.embedder.chunks[idx],
                    'score': float(score),
                    'index': int(idx)
                })
        
        return results
    
    def get_top_score(self, results):
        if not results:
            return 0.0
        return results[0]['score']
