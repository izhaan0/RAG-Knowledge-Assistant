#!/usr/bin/env python3
"""
RAG Knowledge Assistant - Streamlit Cloud Deployment
Main application file for Streamlit Cloud deployment
"""

# Import necessary libraries
import streamlit as st
import os
import uuid
import tempfile
from datetime import datetime
from typing import List, Dict
import requests
import json

# Import our components
from app.document_processor import DocumentProcessor
from app.vector_store import VectorStore
from app.llm_client import LLMClient
from app.models import Document, DocumentChunk

# Configure Streamlit page
st.set_page_config(
    page_title="RAG Knowledge Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize components (with caching for performance)
@st.cache_resource
def initialize_components():
    """Initialize RAG components with caching"""
    document_processor = DocumentProcessor()
    vector_store = VectorStore()
    llm_client = LLMClient()
    return document_processor, vector_store, llm_client

def process_uploaded_file(uploaded_file, document_processor, vector_store):
    """Process uploaded file and add to vector store"""
    try:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_file_path = tmp_file.name
        
        # Process document
        document = document_processor.process_document(tmp_file_path, uploaded_file.name)
        
        # Add to vector store
        vector_store.add_document(document)
        
        # Clean up temp file
        os.unlink(tmp_file_path)
        
        return document
        
    except Exception as e:
        st.error(f"Error processing document: {str(e)}")
        return None

def query_documents(question: str, vector_store, llm_client, max_docs: int = 5):
    """Query documents and generate answer"""
    try:
        # Retrieve relevant chunks
        retrieved_chunks = vector_store.search(question, k=max_docs)
        
        if not retrieved_chunks:
            return {
                "answer": "Information not available in the provided documents.",
                "sources": [],
                "retrieved_chunks": []
            }
        
        # Generate answer using LLM
        answer = llm_client.generate_answer(question, retrieved_chunks)
        
        # Prepare sources
        sources = []
        for chunk, score in retrieved_chunks:
            sources.append({
                "filename": chunk.metadata['filename'],
                "chunk_number": chunk.metadata['chunk_number'],
                "similarity_score": score
            })
        
        return {
            "answer": answer,
            "sources": sources,
            "retrieved_chunks": retrieved_chunks
        }
        
    except Exception as e:
        return {
            "answer": f"Error processing query: {str(e)}",
            "sources": [],
            "retrieved_chunks": []
        }

def main():
    st.title("🤖 RAG Knowledge Assistant")
    st.markdown("Upload documents and ask questions to get AI-powered answers with source citations.")
    
    st.write("Starting main function...")
    # Initialize components
    try:
        document_processor, vector_store, llm_client = initialize_components()
        st.write("Components initialized.")
    except Exception as e:
        st.error(f"Error initializing components: {str(e)}")
        st.info("Please check your OpenRouter API key configuration in Streamlit secrets.")
        st.stop()
    
    # Sidebar for document management
    with st.sidebar:
        st.header("📁 Document Management")
        
        # System status
        doc_count = vector_store.get_document_count()
        chunk_count = vector_store.get_chunk_count()
        
        if doc_count > 0:
            st.success("✅ System Ready")
            st.info(f"📄 Documents: {doc_count}")
            st.info(f"📝 Chunks: {chunk_count}")
        else:
            st.warning("📄 No documents uploaded yet")
        
        st.divider()
        
        # File upload
        st.subheader("Upload Documents")
        uploaded_files = st.file_uploader(
            "Choose files",
            type=['pdf', 'docx', 'txt'],
            accept_multiple_files=True,
            help="Upload PDF, DOCX, or TXT files"
        )
        
        if uploaded_files:
            if st.button("Process Uploaded Files"):
                with st.spinner(f"Processing {len(uploaded_files)} files..."):
                    for uploaded_file in uploaded_files:
                        document = process_uploaded_file(uploaded_file, document_processor, vector_store)
                        if document:
                            st.success(f"✅ Processed {uploaded_file.name}")
                            st.info(f"Created {len(document.chunks)} chunks")
                    st.rerun()
        
        st.divider()
        
        # Clear documents
        if st.button("🗑️ Clear All Documents", type="secondary"):
            if st.session_state.get("confirm_clear", False):
                try:
                    vector_store.clear_index()
                    st.success("✅ All documents cleared")
                    st.session_state.confirm_clear = False
                    st.rerun()
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
            else:
                st.session_state.confirm_clear = True
                st.warning("Click again to confirm deletion")
    
    # Main chat interface
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("💬 Ask Questions")
        
        # Initialize chat history
        if "messages" not in st.session_state:
            st.session_state.messages = []
        
        # Display chat messages
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if message["role"] == "assistant" and "sources" in message:
                    with st.expander("📚 Sources"):
                        for source in message["sources"]:
                            st.write(f"• **{source['filename']}** (Chunk {source['chunk_number']}) - Similarity: {source['similarity_score']:.3f}")
        
        # Chat input
        if prompt := st.chat_input("Ask a question about your documents..."):
            # Add user message to chat history
            st.session_state.messages.append({"role": "user", "content": prompt})
            
            # Display user message
            with st.chat_message("user"):
                st.markdown(prompt)
            
            # Get AI response
            with st.chat_message("assistant"):
                with st.spinner("Searching documents and generating answer..."):
                    response = query_documents(prompt, vector_store, llm_client)
                    st.markdown(response["answer"])
                    
                    # Add assistant message to chat history
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": response["answer"],
                        "sources": response["sources"],
                        "retrieved_chunks": response["retrieved_chunks"]
                    })
                    
                    # Display sources
                    if response["sources"]:
                        with st.expander("📚 Sources"):
                            for source in response["sources"]:
                                st.write(f"• **{source['filename']}** (Chunk {source['chunk_number']}) - Similarity: {source['similarity_score']:.3f}")
    
    with col2:
        st.header("🔍 Retrieved Context")
        
        # Show retrieved chunks for the last query
        if st.session_state.messages and len(st.session_state.messages) > 0:
            last_message = st.session_state.messages[-1]
            if last_message["role"] == "assistant" and "retrieved_chunks" in last_message:
                try:
                    for i, (chunk, score) in enumerate(last_message["retrieved_chunks"][:3], 1):
                        with st.expander(f"Chunk {i}: {chunk.metadata['filename']}"):
                            st.write(f"**Similarity:** {score:.3f}")
                            st.write(f"**Content:**")
                            content = chunk.content[:500] + "..." if len(chunk.content) > 500 else chunk.content
                            st.write(content)
                except:
                    st.info("No context available")
        else:
            st.info("Ask a question to see retrieved document chunks here")

if __name__ == "__main__":
    main()