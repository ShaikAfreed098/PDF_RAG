from typing import List, Dict, Any
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from config.settings import CHUNK_SIZE, CHUNK_OVERLAP
from src.utils import logger

def split_pages(pages: List[Dict[str, Any]]) -> List[Document]:
    """
    Splits extracted pages into smaller, semantically coherent chunks using
    RecursiveCharacterTextSplitter, preserving metadata.
    
    Args:
        pages (List[Dict[str, Any]]): List of page dictionaries with keys:
                                      'source_filename', 'page_number', 'text'.
                                      
    Returns:
        List[Document]: List of LangChain Document objects ready for embedding insertion.
    """
    logger.info("Initializing text splitter with chunk_size=%d, chunk_overlap=%d...", CHUNK_SIZE, CHUNK_OVERLAP)
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    
    chunked_documents = []
    
    for page in pages:
        filename = page["source_filename"]
        page_num = page["page_number"]
        text = page["text"]
        
        # Skip pages with zero text content
        if not text.strip():
            logger.debug(f"Skipping empty text on page {page_num} of {filename}")
            continue
            
        # Split text into chunks for the current page
        chunks = text_splitter.split_text(text)
        logger.debug(f"Split page {page_num} of {filename} into {len(chunks)} chunks")
        
        for idx, chunk_text in enumerate(chunks):
            # Generate unique chunk ID
            chunk_id = f"{filename}_p{page_num}_c{idx}"
            
            # Create LangChain Document with metadata
            doc = Document(
                page_content=chunk_text,
                metadata={
                    "chunk_id": chunk_id,
                    "source_filename": filename,
                    "page_number": page_num
                }
            )
            chunked_documents.append(doc)
            
    logger.info(f"Splitting completed. Total chunks generated: {len(chunked_documents)}")
    return chunked_documents
