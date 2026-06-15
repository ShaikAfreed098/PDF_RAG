import logging
import os
from pathlib import Path
from config.settings import MAX_FILE_SIZE_MB, ALLOWED_EXTENSIONS

def setup_logging(name: str = "pdf_rag") -> logging.Logger:
    """
    Configures and returns a logger with standard formatting.
    
    Args:
        name (str): Name of the logger.
        
    Returns:
        logging.Logger: Configured logger.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        
        # Console handler
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        logger.addHandler(ch)
        
    return logger

# Initialize logger
logger = setup_logging()

def validate_pdf(file_path: Path) -> bool:
    """
    Validates if a file exists, has a PDF extension, and does not exceed size limits.
    
    Args:
        file_path (Path): Path to the file to validate.
        
    Returns:
        bool: True if valid, False otherwise.
        
    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If file is not a PDF or exceeds maximum size.
    """
    if not file_path.exists():
        logger.error(f"File not found: {file_path}")
        raise FileNotFoundError(f"File not found: {file_path}")
        
    if file_path.suffix.lower() not in ALLOWED_EXTENSIONS:
        logger.error(f"Invalid file extension: {file_path.suffix}. Only PDF is allowed.")
        raise ValueError(f"Invalid file extension: {file_path.suffix}. Only PDF is allowed.")
        
    file_size_mb = file_path.stat().st_size / (1024 * 1024)
    if file_size_mb > MAX_FILE_SIZE_MB:
        logger.error(f"File size {file_size_mb:.2f} MB exceeds limit of {MAX_FILE_SIZE_MB} MB.")
        raise ValueError(f"File size {file_size_mb:.2f} MB exceeds limit of {MAX_FILE_SIZE_MB} MB.")
        
    logger.info(f"File validation successful: {file_path.name} ({file_size_mb:.2f} MB)")
    return True
