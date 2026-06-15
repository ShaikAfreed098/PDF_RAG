import pytest
from pathlib import Path
from typing import List
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from src.vector_store import (
    create_vector_store,
    save_vector_store,
    load_vector_store,
    append_to_vector_store,
    similarity_search
)

# Mock Embedding Client for local unit tests without external API calls
class MockEmbeddings(Embeddings):
    """Mocks GoogleGenAIEmbeddings interface by returning static dummy vectors."""
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        # gemini-embedding-001 returns 3072-dimensional vectors
        return [[0.1] * 3072 for _ in texts]
        
    def embed_query(self, text: str) -> List[float]:
        return [0.1] * 3072

@pytest.fixture
def sample_documents() -> List[Document]:
    """Provides a list of standard chunk documents for index building."""
    return [
        Document(
            page_content="Python is an interpreted, high-level, general-purpose programming language.",
            metadata={"chunk_id": "doc1_p1_c0", "source_filename": "doc1.pdf", "page_number": 1}
        ),
        Document(
            page_content="FAISS is a library for efficient similarity search and clustering of dense vectors.",
            metadata={"chunk_id": "doc2_p1_c0", "source_filename": "doc2.pdf", "page_number": 1}
        )
    ]

def test_create_and_search_vector_store(sample_documents: List[Document]):
    """Verifies that vector store is created from docs and similarity searches return them."""
    embeddings = MockEmbeddings()
    db = create_vector_store(sample_documents, embeddings)
    
    # Query matching
    results = similarity_search(db, "python language", k=1)
    assert len(results) == 1
    # Since mock embeddings return identical vectors, any match is valid, but let's assert structure
    assert isinstance(results[0], Document)
    assert results[0].metadata["source_filename"] in ["doc1.pdf", "doc2.pdf"]

def test_save_and_load_vector_store(sample_documents: List[Document], tmp_path: Path):
    """Tests saving the vector store index to disk and reloading it."""
    embeddings = MockEmbeddings()
    db = create_vector_store(sample_documents, embeddings)
    
    save_vector_store(db, tmp_path)
    
    # Check if index files exist on disk
    assert (tmp_path / "index.faiss").exists()
    assert (tmp_path / "index.pkl").exists()
    
    # Reload and search
    reloaded_db = load_vector_store(tmp_path, embeddings)
    results = similarity_search(reloaded_db, "FAISS vector search", k=1)
    assert len(results) == 1
    assert "chunk_id" in results[0].metadata

def test_append_to_vector_store(sample_documents: List[Document], tmp_path: Path):
    """Tests appending new documents incrementally to an existing FAISS index."""
    embeddings = MockEmbeddings()
    
    # 1. Create first document and save index
    doc1 = [sample_documents[0]]
    db = append_to_vector_store(doc1, embeddings, tmp_path)
    
    # Verify index contains doc1
    results = similarity_search(db, "dummy query", k=10)
    assert len(results) == 1
    assert results[0].metadata["source_filename"] == "doc1.pdf"
    
    # 2. Append second document to existing index
    doc2 = [sample_documents[1]]
    db_updated = append_to_vector_store(doc2, embeddings, tmp_path)
    
    # Verify index contains BOTH documents
    all_results = similarity_search(db_updated, "dummy query", k=10)
    assert len(all_results) == 2
    sources = {doc.metadata["source_filename"] for doc in all_results}
    assert sources == {"doc1.pdf", "doc2.pdf"}
