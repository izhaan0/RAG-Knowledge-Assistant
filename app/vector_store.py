import os
import json
import pickle
import numpy as np
import faiss
from typing import List, Dict, Tuple
from sentence_transformers import SentenceTransformer

from config.settings import settings
from app.models import Document, DocumentChunk

class VectorStore:
    def __init__(self):
        self.embedding_model = SentenceTransformer(settings.EMBEDDING_MODEL)
        self.dimension = self.embedding_model.get_sentence_embedding_dimension()
        self.index = faiss.IndexFlatIP(self.dimension)  # Inner product for cosine similarity
        self.chunk_metadata = {}  # Store chunk metadata
        self.vector_db_path = settings.VECTOR_DB_PATH
        
        # Create directory if it doesn't exist
        os.makedirs(self.vector_db_path, exist_ok=True)
        
        # Load existing index if available
        self.load_index()
    
    def add_document(self, document: Document):
        """Add document chunks to the vector store"""
        embeddings = []
        for chunk in document.chunks:
            if chunk.embedding:
                embeddings.append(chunk.embedding)
                self.chunk_metadata[chunk.id] = {
                    "content": chunk.content,
                    "metadata": chunk.metadata,
                    "document_id": document.id,
                    "filename": document.filename
                }
        
        if embeddings:
            # Normalize embeddings for cosine similarity
            embeddings_array = np.array(embeddings, dtype=np.float32)
            faiss.normalize_L2(embeddings_array)
            
            # Add to FAISS index
            self.index.add(embeddings_array)
            
        # Save updated index
        self.save_index()
    
    def search(self, query: str, k: int = 5) -> List[Dict]:
        """Search for similar chunks"""
        if self.index.ntotal == 0:
            return []
        
        # Generate query embedding
        query_embedding = self.embedding_model.encode([query])
        query_embedding = np.array(query_embedding, dtype=np.float32)
        faiss.normalize_L2(query_embedding)
        
        # Search
        scores, indices = self.index.search(query_embedding, k)
        
        results = []
        chunk_ids = list(self.chunk_metadata.keys())
        
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(chunk_ids):
                chunk_id = chunk_ids[idx]
                chunk_data = self.chunk_metadata[chunk_id]
                results.append({
                    "chunk_id": chunk_id,
                    "content": chunk_data["content"],
                    "metadata": chunk_data["metadata"],
                    "filename": chunk_data["filename"],
                    "similarity_score": float(score)
                })
        
        return results
    
    def save_index(self):
        """Save FAISS index and metadata to disk"""
        index_path = os.path.join(self.vector_db_path, "faiss_index.bin")
        metadata_path = os.path.join(self.vector_db_path, "metadata.pkl")
        
        # Save FAISS index
        faiss.write_index(self.index, index_path)
        
        # Save metadata
        with open(metadata_path, 'wb') as f:
            pickle.dump(self.chunk_metadata, f)
    
    def load_index(self):
        """Load FAISS index and metadata from disk"""
        index_path = os.path.join(self.vector_db_path, "faiss_index.bin")
        metadata_path = os.path.join(self.vector_db_path, "metadata.pkl")
        
        if os.path.exists(index_path) and os.path.exists(metadata_path):
            # Load FAISS index
            self.index = faiss.read_index(index_path)
            
            # Load metadata
            with open(metadata_path, 'rb') as f:
                self.chunk_metadata = pickle.load(f)
    
    def get_document_count(self) -> int:
        """Get number of unique documents in the store"""
        unique_docs = set()
        for chunk_data in self.chunk_metadata.values():
            unique_docs.add(chunk_data["filename"])
        return len(unique_docs)
    
    def get_chunk_count(self) -> int:
        """Get total number of chunks in the store"""
        return len(self.chunk_metadata)
    
    def clear_index(self):
        """Clear all data from the vector store"""
        self.index = faiss.IndexFlatIP(self.dimension)
        self.chunk_metadata = {}
        self.save_index()