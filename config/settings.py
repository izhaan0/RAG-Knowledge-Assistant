import os
from dotenv import load_dotenv

load_dotenv()

class Settings:
    # API Keys
    OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
    OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    
    # Document Processing
    CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 500))
    CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 50))
    
    # Retrieval
    MAX_RETRIEVED_DOCS = int(os.getenv("MAX_RETRIEVED_DOCS", 5))
    
    # Storage
    VECTOR_DB_PATH = os.getenv("VECTOR_DB_PATH", "./data/vector_db")
    UPLOAD_DIR = os.getenv("UPLOAD_DIR", "./data/uploads")
    
    # Models
    EMBEDDING_MODEL = "all-MiniLM-L6-v2"
    LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-3.5-turbo")  # OpenRouter format
    
    # System Prompt
    SYSTEM_PROMPT = """You are a helpful assistant that answers questions based only on the provided document context. 
    
    IMPORTANT RULES:
    1. Only use information from the provided document chunks to answer questions
    2. If the answer is not found in the provided documents, respond with "Information not available in the provided documents."
    3. Always cite the source document and chunk number for your answers
    4. Be precise and factual - do not make assumptions or add information not in the documents
    5. If multiple documents contain relevant information, cite all relevant sources
    
    Format your response as:
    [Your answer based on the documents]
    
    Sources: [Document name, chunk X], [Document name, chunk Y]"""

settings = Settings()