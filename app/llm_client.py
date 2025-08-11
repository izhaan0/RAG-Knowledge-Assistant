from openai import OpenAI
from typing import List, Dict
from config.settings import settings

class LLMClient:
    def __init__(self):
        # Configure OpenAI client to use OpenRouter
        self.client = OpenAI(
            api_key=settings.OPENROUTER_API_KEY,
            base_url=settings.OPENROUTER_BASE_URL
        )
        self.model = settings.LLM_MODEL
        self.system_prompt = settings.SYSTEM_PROMPT
    
    def generate_answer(self, question: str, retrieved_chunks: List[Dict]) -> str:
        """Generate an answer based on retrieved chunks"""
        
        # Prepare context from retrieved chunks
        context = self._prepare_context(retrieved_chunks)
        
        # Create user prompt
        user_prompt = f"""Context from documents:
{context}

Question: {question}

Please provide a comprehensive answer based only on the information in the provided context. Remember to cite your sources."""
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.1,  # Low temperature for factual responses
                max_tokens=1000,
                extra_headers={
                    "HTTP-Referer": "https://github.com/Sane219/RAD-Knowledge-Assistant",
                    "X-Title": "RAG Knowledge Assistant"
                }
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            return f"Error generating response: {str(e)}"
    
    def _prepare_context(self, retrieved_chunks: List[Dict]) -> str:
        """Prepare context string from retrieved chunks"""
        context_parts = []
        
        for i, chunk in enumerate(retrieved_chunks, 1):
            filename = chunk.get("filename", "Unknown")
            chunk_num = chunk.get("metadata", {}).get("chunk_number", i)
            content = chunk.get("content", "")
            
            context_part = f"""[Document: {filename}, Chunk {chunk_num}]
{content}
"""
            context_parts.append(context_part)
        
        return "\n".join(context_parts)