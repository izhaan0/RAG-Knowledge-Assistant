import os
import uuid
from typing import List, Dict
from datetime import datetime
import PyPDF2
from docx import Document as DocxDocument
from sentence_transformers import SentenceTransformer
import tiktoken

from config.settings import settings
from app.models import Document, DocumentChunk

class DocumentProcessor:
    def __init__(self):
        self.embedding_model = SentenceTransformer(settings.EMBEDDING_MODEL)
        self.tokenizer = tiktoken.get_encoding("cl100k_base")
        
    def extract_text(self, file_path: str, file_type: str) -> str:
        """Extract text from different file formats"""
        if file_type == "pdf":
            return self._extract_pdf_text(file_path)
        elif file_type == "docx":
            return self._extract_docx_text(file_path)
        elif file_type == "txt":
            return self._extract_txt_text(file_path)
        else:
            raise ValueError(f"Unsupported file type: {file_type}")
    
    def _extract_pdf_text(self, file_path: str) -> str:
        text = ""
        with open(file_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
        return text
    
    def _extract_docx_text(self, file_path: str) -> str:
        doc = DocxDocument(file_path)
        text = ""
        for paragraph in doc.paragraphs:
            text += paragraph.text + "\n"
        return text
    
    def _extract_txt_text(self, file_path: str) -> str:
        with open(file_path, 'r', encoding='utf-8') as file:
            return file.read()    

    def chunk_text(self, text: str, filename: str) -> List[DocumentChunk]:
        """Split text into semantic chunks with overlap"""
        chunks = []
        tokens = self.tokenizer.encode(text)
        
        chunk_size = settings.CHUNK_SIZE
        overlap = settings.CHUNK_OVERLAP
        
        for i in range(0, len(tokens), chunk_size - overlap):
            chunk_tokens = tokens[i:i + chunk_size]
            chunk_text = self.tokenizer.decode(chunk_tokens)
            
            if len(chunk_text.strip()) < 50:  # Skip very short chunks
                continue
                
            chunk_id = str(uuid.uuid4())
            metadata = {
                "filename": filename,
                "chunk_number": len(chunks) + 1,
                "start_token": i,
                "end_token": min(i + chunk_size, len(tokens)),
                "token_count": len(chunk_tokens)
            }
            
            chunk = DocumentChunk(
                id=chunk_id,
                content=chunk_text,
                metadata=metadata
            )
            chunks.append(chunk)
            
        return chunks
    
    def generate_embeddings(self, chunks: List[DocumentChunk]) -> List[DocumentChunk]:
        """Generate embeddings for document chunks"""
        texts = [chunk.content for chunk in chunks]
        embeddings = self.embedding_model.encode(texts)
        
        for chunk, embedding in zip(chunks, embeddings):
            chunk.embedding = embedding.tolist()
            
        return chunks
    
    def process_document(self, file_path: str, filename: str) -> Document:
        """Process a document: extract text, chunk, and generate embeddings"""
        file_type = filename.split('.')[-1].lower()
        
        # Extract text
        text = self.extract_text(file_path, file_type)
        
        # Create chunks
        chunks = self.chunk_text(text, filename)
        
        # Generate embeddings
        chunks = self.generate_embeddings(chunks)
        
        # Create document object
        document = Document(
            id=str(uuid.uuid4()),
            filename=filename,
            content=text,
            chunks=chunks,
            upload_time=datetime.now(),
            file_type=file_type
        )
        
        return document