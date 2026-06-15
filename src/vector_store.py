import os
from pathlib import Path
from typing import List
from langchain.schema import Document
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenAIEmbeddings
from src.utils import logger

def create_vector_store(documents: List[Document], embeddings: GoogleGenAIEmbeddings) -> FAISS:
    """
    Creates a new FAISS vector store from a list of documents.
    
    Args:
        documents (List[Document]): The chunked documents to index.
        embeddings (GoogleGenAIEmbeddings): The embeddings client.
        
    Returns:
        FAISS: The constructed FAISS index.
    """
    logger.info(f"Creating FAISS vector store with {len(documents)} documents...")
    try:
        db = FAISS.from_documents(documents, embeddings)
        logger.info("FAISS vector store created successfully.")
        return db
    except Exception as e:
        logger.error(f"Failed to create FAISS vector store: {str(e)}")
        raise

def save_vector_store(db: FAISS, path: Path) -> None:
    """
    Saves the FAISS vector store locally.
    
    Args:
        db (FAISS): The FAISS index.
        path (Path): The directory path where the index should be saved.
    """
    logger.info(f"Saving FAISS index to {path}...")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        db.save_local(str(path))
        logger.info("FAISS index saved successfully.")
    except Exception as e:
        logger.error(f"Failed to save FAISS vector store to {path}: {str(e)}")
        raise

def load_vector_store(path: Path, embeddings: GoogleGenAIEmbeddings) -> FAISS:
    """
    Loads a FAISS vector store from a local path.
    
    Args:
        path (Path): The directory path containing the FAISS index.
        embeddings (GoogleGenAIEmbeddings): The embeddings client.
        
    Returns:
        FAISS: The loaded FAISS index.
    """
    logger.info(f"Loading FAISS index from {path}...")
    if not (path / "index.faiss").exists():
        logger.error(f"FAISS index file not found in directory: {path}")
        raise FileNotFoundError(f"FAISS index file not found in directory: {path}")
        
    try:
        # allow_dangerous_deserialization is required for local FAISS loading
        db = FAISS.load_local(str(path), embeddings, allow_dangerous_deserialization=True)
        logger.info("FAISS index loaded successfully.")
        return db
    except Exception as e:
        logger.error(f"Failed to load FAISS vector store: {str(e)}")
        raise

def append_to_vector_store(documents: List[Document], embeddings: GoogleGenAIEmbeddings, path: Path) -> FAISS:
    """
    Appends new documents to an existing FAISS vector store, or creates a new one if it doesn't exist.
    
    Args:
        documents (List[Document]): The new documents to add.
        embeddings (GoogleGenAIEmbeddings): The embeddings client.
        path (Path): The directory path of the FAISS index.
        
    Returns:
        FAISS: The updated FAISS index.
    """
    index_file = path / "index.faiss"
    if index_file.exists():
        logger.info(f"Existing vector store found at {path}. Appending documents...")
        try:
            db = load_vector_store(path, embeddings)
            db.add_documents(documents)
            logger.info("Documents successfully appended.")
            save_vector_store(db, path)
            return db
        except Exception as e:
            logger.error(f"Failed to append documents to vector store: {str(e)}")
            raise
    else:
        logger.info(f"No existing vector store found at {path}. Creating new index...")
        db = create_vector_store(documents, embeddings)
        save_vector_store(db, path)
        return db

def similarity_search(db: FAISS, query: str, k: int = 5) -> List[Document]:
    """
    Performs a similarity search on the FAISS index.
    
    Args:
        db (FAISS): The FAISS index to search.
        query (str): The search query text.
        k (int): The number of top documents to retrieve.
        
    Returns:
        List[Document]: List of most similar documents.
    """
    logger.info(f"Performing similarity search for query: '{query}' with k={k}...")
    try:
        results = db.similarity_search(query, k=k)
        logger.info(f"Search completed. Found {len(results)} matches.")
        return results
    except Exception as e:
        logger.error(f"Similarity search failed: {str(e)}")
        raise
