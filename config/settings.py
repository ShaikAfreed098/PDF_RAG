import os
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
INDEX_DIR = DATA_DIR / "faiss_index"

# Create directories if they do not exist
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
INDEX_DIR.mkdir(parents=True, exist_ok=True)

# File Validation
MAX_FILE_SIZE_MB = 10
ALLOWED_EXTENSIONS = {".pdf"}

# Chunking Parameters
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100

# Retrieval & LLM Configuration
TOP_K = 5
EMBEDDING_MODEL = "models/gemini-embedding-001"
LLM_MODEL = "gemini-2.5-flash"

# System Prompt for grounded QA
SYSTEM_PROMPT = """You are an expert AI assistant providing answers grounded strictly in the provided context from PDF documents.

CONTEXT:
{context}

INSTRUCTIONS:
1. Answer the question based ONLY on the context provided above.
2. If the answer cannot be found in the context, state clearly: "I cannot find the answer to this question in the uploaded document(s)." Do not attempt to make up or hallucinate an answer.
3. Every time you present a fact or answer from the context, you must cite the page number(s) from which it was extracted in format: (Page X), where X is the page number.
4. If context from multiple pages is used, list all relevant pages (e.g., (Page 2, Page 5)).
5. Keep your answer professional, concise, and accurate to the source material. Do not mention "based on the context provided" or similar phrases; just answer directly while incorporating the page citations.
"""

# Prompt for rephrasing follow-up questions
CONDENSE_QUESTION_PROMPT = """Given the following conversation history and a follow-up question, rephrase the follow-up question to be a standalone question that can be searched in a vector database to find relevant context. Do NOT answer the question. Just return the rephrased standalone question.

Chat History:
{chat_history}
Follow-up Question: {question}
Standalone Question:"""
