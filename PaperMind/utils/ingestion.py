"""
E03: PDF Document Ingestion and Text Chunking for RAG
=====================================================
Handles loading PDF files and splitting them into chunks
suitable for vector storage and retrieval.
"""

import os
import tempfile
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_pdf(uploaded_file):
    """
    Load a PDF from a Streamlit uploaded file.
    Returns a list of LangChain Document objects (one per page).
    """
    # Save uploaded file to a temp location
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.getbuffer())
        tmp_path = tmp.name

    try:
        loader = PyPDFLoader(tmp_path)
        documents = loader.load()
        return documents
    finally:
        # Clean up temp file
        os.unlink(tmp_path)


def chunk_documents(documents, chunk_size=1000, chunk_overlap=200):
    """
    Split documents into chunks using RecursiveCharacterTextSplitter.
    
    Args:
        documents: List of LangChain Document objects
        chunk_size: Maximum size of each chunk (in characters)
        chunk_overlap: Overlap between consecutive chunks
    
    Returns:
        List of chunked Document objects
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
        is_separator_regex=False,
    )
    chunks = text_splitter.split_documents(documents)
    return chunks


def get_full_text(documents):
    """Extract full text from all document pages."""
    return "\n\n".join([doc.page_content for doc in documents])


def get_chunk_stats(chunks):
    """
    Get statistics about the document chunks.
    
    Returns:
        Dictionary with chunk statistics
    """
    if not chunks:
        return {"total_chunks": 0}

    lengths = [len(chunk.page_content) for chunk in chunks]

    return {
        "total_chunks": len(chunks),
        "avg_chunk_size": sum(lengths) // len(lengths),
        "min_chunk_size": min(lengths),
        "max_chunk_size": max(lengths),
        "total_characters": sum(lengths),
        "total_words": sum(len(chunk.page_content.split()) for chunk in chunks),
    }


def preview_chunks(chunks, n=5):
    """
    Get a preview of the first n chunks.
    
    Returns:
        List of dictionaries with chunk info
    """
    previews = []
    for i, chunk in enumerate(chunks[:n]):
        previews.append({
            "index": i + 1,
            "size": len(chunk.page_content),
            "words": len(chunk.page_content.split()),
            "preview": chunk.page_content[:300] + "..." if len(chunk.page_content) > 300 else chunk.page_content,
            "metadata": chunk.metadata
        })
    return previews
