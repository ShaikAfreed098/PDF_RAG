import pytest
from pathlib import Path
from tests.generate_test_pdf import generate_sample_pdf
from src.pdf_processor import extract_pages

@pytest.fixture(scope="module")
def sample_pdf_path(tmp_path_factory) -> Path:
    """Fixture to build a temporary PDF for test execution."""
    temp_dir = tmp_path_factory.mktemp("data")
    pdf_path = temp_dir / "sample_doc.pdf"
    generate_sample_pdf(pdf_path)
    return pdf_path

def test_extract_pages_success(sample_pdf_path: Path):
    """Verifies that pages text and numbers are correctly extracted."""
    pages = extract_pages(sample_pdf_path)
    
    # Assert counts and properties
    assert len(pages) == 3
    
    # Verify metadata fields are preserved
    for page in pages:
        assert "source_filename" in page
        assert "page_number" in page
        assert "text" in page
        assert page["source_filename"] == "sample_doc.pdf"
        
    # Verify specific text matching per page
    assert pages[0]["page_number"] == 1
    assert "project goal" in pages[0]["text"].lower()
    
    assert pages[1]["page_number"] == 2
    assert "gemini" in pages[1]["text"].lower()
    
    assert pages[2]["page_number"] == 3
    assert "faiss" in pages[2]["text"].lower()

def test_extract_pages_file_not_found():
    """Confirms FileNotFoundError is raised for invalid paths."""
    with pytest.raises(FileNotFoundError):
        extract_pages(Path("c:/PDF_RAG/tests/non_existent_file.pdf"))

def test_extract_pages_invalid_extension(tmp_path: Path):
    """Verifies ValueError is raised for non-PDF extensions."""
    invalid_file = tmp_path / "text.txt"
    invalid_file.write_text("Plain text dummy content.")
    with pytest.raises(ValueError, match="Only PDF is allowed"):
        extract_pages(invalid_file)
