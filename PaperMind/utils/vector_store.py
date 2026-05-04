"""
Vector Store Management
========================
Handles ChromaDB vector store creation, persistence, and retrieval.
Uses HuggingFace embeddings (free, local — no API key needed).
"""

import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# Persistence directory for ChromaDB
PERSIST_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "chroma_db")


def get_embeddings():
    """
    Get HuggingFace embedding model.
    Uses all-MiniLM-L6-v2 — fast, lightweight, and free.
    """
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )


def create_vector_store(chunks, collection_name="papermind"):
    """
    Create a ChromaDB vector store from document chunks.
    Persists to disk for later retrieval.
    
    Args:
        chunks: List of LangChain Document objects
        collection_name: Name for the ChromaDB collection
    
    Returns:
        Chroma vector store instance
    """
    embeddings = get_embeddings()

    # Ensure persist directory exists
    os.makedirs(PERSIST_DIR, exist_ok=True)

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=PERSIST_DIR,
        collection_name=collection_name
    )

    return vector_store


def load_vector_store(collection_name="papermind"):
    """
    Load an existing ChromaDB vector store from disk.
    
    Returns:
        Chroma vector store instance, or None if not found
    """
    if not os.path.exists(PERSIST_DIR):
        return None

    try:
        embeddings = get_embeddings()
        vector_store = Chroma(
            persist_directory=PERSIST_DIR,
            embedding_function=embeddings,
            collection_name=collection_name
        )
        # Check if there are any documents
        if vector_store._collection.count() == 0:
            return None
        return vector_store
    except Exception:
        return None


def get_retriever(vector_store=None, k=4):
    """
    Get a retriever from the vector store.
    
    Args:
        vector_store: Chroma instance (loads from disk if None)
        k: Number of documents to retrieve
    
    Returns:
        LangChain Retriever instance
    """
    if vector_store is None:
        vector_store = load_vector_store()

    if vector_store is None:
        return None

    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k}
    )


def clear_vector_store():
    """Delete the persisted vector store."""
    import shutil
    if os.path.exists(PERSIST_DIR):
        shutil.rmtree(PERSIST_DIR)
        return True
    return False


def get_store_info():
    """Get information about the current vector store."""
    vs = load_vector_store()
    if vs is None:
        return {"status": "empty", "document_count": 0}

    count = vs._collection.count()
    return {
        "status": "loaded",
        "document_count": count,
        "persist_directory": PERSIST_DIR
    }
