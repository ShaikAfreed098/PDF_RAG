import pdfplumber
from pathlib import Path
from typing import List, Dict, Any
from src.utils import logger, validate_pdf

def extract_pages(file_path: Path) -> List[Dict[str, Any]]:
    """
    Extracts text page-by-page from a PDF file using pdfplumber.
    
    Args:
        file_path (Path): Path to the PDF file.
        
    Returns:
        List[Dict[str, Any]]: A list of dictionaries containing page number, text content,
                              and source filename.
                              
    Raises:
        ValueError: If no text could be extracted from the PDF.
        Exception: For general PDF reading errors.
    """
    # Validate file before processing
    validate_pdf(file_path)
    
    pages_data = []
    source_filename = file_path.name
    
    logger.info(f"Starting text extraction for {source_filename}...")
    
    try:
        with pdfplumber.open(file_path) as pdf:
            # Check if PDF is encrypted or empty
            if not pdf.pages:
                logger.error(f"PDF file has no pages: {source_filename}")
                raise ValueError(f"The PDF file '{source_filename}' is empty.")
                
            for idx, page in enumerate(pdf.pages):
                page_number = idx + 1
                text = page.extract_text()
                
                # If page.extract_text() returns None, treat it as empty string
                text_content = text.strip() if text else ""
                
                pages_data.append({
                    "source_filename": source_filename,
                    "page_number": page_number,
                    "text": text_content
                })
                logger.debug(f"Extracted page {page_number} of {source_filename} ({len(text_content)} chars)")
                
    except Exception as e:
        logger.error(f"Error opening or reading PDF '{source_filename}': {str(e)}")
        raise
        
    # Check if we extracted any text across the entire document
    total_chars = sum(len(p["text"]) for p in pages_data)
    if total_chars == 0:
        logger.error(f"No text could be extracted from {source_filename}. Might be scanned images.")
        raise ValueError(
            f"Could not extract any text from '{source_filename}'. "
            "The file might consist entirely of scanned images or require OCR."
        )
        
    logger.info(f"Successfully extracted {len(pages_data)} pages from {source_filename} (Total characters: {total_chars})")
    return pages_data
