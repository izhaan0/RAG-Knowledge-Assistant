from pydantic import BaseModel
from typing import List, Optional
from datetime import datetime

class DocumentChunk(BaseModel):
    id: str
    content: str
    metadata: dict
    embedding: Optional[List[float]] = None

class Document(BaseModel):
    id: str
    filename: str
    content: str
    chunks: List[DocumentChunk]
    upload_time: datetime
    file_type: str

class QueryRequest(BaseModel):
    question: str
    max_docs: Optional[int] = 5

class QueryResponse(BaseModel):
    answer: str
    sources: List[dict]
    retrieved_chunks: List[dict]
    confidence_score: Optional[float] = None

class UploadResponse(BaseModel):
    message: str
    document_id: str
    filename: str
    chunks_created: int