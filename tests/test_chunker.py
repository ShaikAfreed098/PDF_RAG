import pytest
from src.chunker import split_pages
from langchain_core.documents import Document

def test_split_pages_splitting_and_metadata():
    """Verifies text is split into chunks and correct metadata is attached."""
    # Construct synthetic pages where page 1 has 1500 chars (exceeds chunk size of 800)
    # and page 2 has 400 chars (fits in one chunk)
    pages = [
        {
            "source_filename": "doc_alpha.pdf",
            "page_number": 1,
            "text": "This is a sentence that will be duplicated. " * 40  # ~1760 characters
        },
        {
            "source_filename": "doc_alpha.pdf",
            "page_number": 2,
            "text": "This is page two content. Short and concise."
        }
    ]
    
    chunks = split_pages(pages)
    
    # Assertions
    assert len(chunks) >= 3  # Page 1 split into at least 2, Page 2 is 1 chunk
    
    # Check structure
    for idx, doc in enumerate(chunks):
        assert isinstance(doc, Document)
        assert len(doc.page_content) <= 800
        assert "chunk_id" in doc.metadata
        assert doc.metadata["source_filename"] == "doc_alpha.pdf"
        
        # Verify chunk ID format
        assert doc.metadata["chunk_id"].startswith("doc_alpha.pdf_p")
        
    # Check that metadata page numbers are correct
    page_numbers = {doc.metadata["page_number"] for doc in chunks}
    assert page_numbers == {1, 2}

def test_split_pages_empty_pages():
    """Verifies that empty pages are gracefully skipped."""
    pages = [
        {
            "source_filename": "empty_doc.pdf",
            "page_number": 1,
            "text": "   "  # Whitespace only
        },
        {
            "source_filename": "empty_doc.pdf",
            "page_number": 2,
            "text": "Valid page two content."
        }
    ]
    
    chunks = split_pages(pages)
    assert len(chunks) == 1
    assert chunks[0].metadata["page_number"] == 2
    assert chunks[0].page_content == "Valid page two content."
