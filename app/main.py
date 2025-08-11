import os
import shutil
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from typing import List

from config.settings import settings
from app.models import QueryRequest, QueryResponse, UploadResponse
from app.document_processor import DocumentProcessor
from app.vector_store import VectorStore
from app.llm_client import LLMClient

# Initialize FastAPI app
app = FastAPI(title="RAG Knowledge Assistant API", version="1.0.0")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize components
document_processor = DocumentProcessor()
vector_store = VectorStore()
llm_client = LLMClient()

# Create upload directory
os.makedirs(settings.UPLOAD_DIR, exist_ok=True)

@app.get("/")
async def root():
    return {"message": "RAG Knowledge Assistant API"}

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "documents": vector_store.get_document_count(),
        "chunks": vector_store.get_chunk_count()
    }

@app.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """Upload and process a document"""
    
    # Validate file type
    allowed_extensions = ['pdf', 'docx', 'txt']
    file_extension = file.filename.split('.')[-1].lower()
    
    if file_extension not in allowed_extensions:
        raise HTTPException(
            status_code=400, 
            detail=f"Unsupported file type. Allowed: {', '.join(allowed_extensions)}"
        )
    
    try:
        # Save uploaded file
        file_path = os.path.join(settings.UPLOAD_DIR, file.filename)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Process document
        document = document_processor.process_document(file_path, file.filename)
        
        # Add to vector store
        vector_store.add_document(document)
        
        return UploadResponse(
            message="Document uploaded and processed successfully",
            document_id=document.id,
            filename=document.filename,
            chunks_created=len(document.chunks)
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing document: {str(e)}")
    
    finally:
        # Clean up uploaded file
        if os.path.exists(file_path):
            os.remove(file_path)

@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """Query documents and get AI-generated answer"""
    
    try:
        # Retrieve relevant chunks
        retrieved_chunks = vector_store.search(
            request.question, 
            k=request.max_docs or settings.MAX_RETRIEVED_DOCS
        )
        
        if not retrieved_chunks:
            return QueryResponse(
                answer="Information not available in the provided documents.",
                sources=[],
                retrieved_chunks=[]
            )
        
        # Generate answer using LLM
        answer = llm_client.generate_answer(request.question, retrieved_chunks)
        
        # Prepare sources
        sources = []
        for chunk in retrieved_chunks:
            sources.append({
                "filename": chunk["filename"],
                "chunk_number": chunk["metadata"]["chunk_number"],
                "similarity_score": chunk["similarity_score"]
            })
        
        return QueryResponse(
            answer=answer,
            sources=sources,
            retrieved_chunks=retrieved_chunks
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")

@app.delete("/documents")
async def clear_documents():
    """Clear all documents from the vector store"""
    try:
        vector_store.clear_index()
        return {"message": "All documents cleared successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error clearing documents: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)