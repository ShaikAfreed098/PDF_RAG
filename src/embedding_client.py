import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from config.settings import EMBEDDING_MODEL
from src.utils import logger

def get_embedding_model() -> GoogleGenerativeAIEmbeddings:
    """
    Initializes and returns the Google Gemini Embeddings model.
    Reads the GEMINI_API_KEY from environment variables.
    
    Returns:
        GoogleGenerativeAIEmbeddings: Configured embedding model.
        
    Raises:
        ValueError: If GEMINI_API_KEY is not set.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        logger.error("GEMINI_API_KEY environment variable is not set.")
        raise ValueError(
            "GEMINI_API_KEY is missing. Please set it in your environment "
            "or a local .env file."
        )
        
    logger.info(f"Initializing Google GenAI Embeddings model: {EMBEDDING_MODEL}")
    
    return GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=api_key
    )
