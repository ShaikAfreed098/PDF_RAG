import pytest
from unittest.mock import patch, MagicMock
from langchain_core.documents import Document
from src.rag_engine import condense_query, synthesize_answer, format_chat_history

def test_format_chat_history():
    """Checks that chat history lists are serialized correctly."""
    chat_history = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there! How can I help you?"},
        {"role": "user", "content": "What is RAG?"}
    ]
    
    formatted = format_chat_history(chat_history)
    expected = (
        "Human: Hello\n"
        "AI: Hi there! How can I help you?\n"
        "Human: What is RAG?"
    )
    assert formatted == expected

def test_condense_query_no_history():
    """Ensures condensation is bypassed if history is empty."""
    mock_llm = MagicMock()
    query = "What is a vector?"
    
    condensed = condense_query(query, [], mock_llm)
    assert condensed == query
    mock_llm.invoke.assert_not_called()

def test_condense_query_with_history():
    """Verifies that follow-up queries are condensed utilizing chat history."""
    mock_llm = MagicMock()
    mock_response = MagicMock()
    mock_response.content = "What is a vector database?"
    mock_llm.invoke.return_value = mock_response
    
    chat_history = [
        {"role": "user", "content": "What is vector search?"},
        {"role": "assistant", "content": "It finds similar embeddings."}
    ]
    
    condensed = condense_query("How do you store them?", chat_history, mock_llm)
    assert condensed == "What is a vector database?"
    mock_llm.invoke.assert_called_once()

@patch("src.rag_engine.get_llm")
def test_synthesize_answer_assembly_and_citations(mock_get_llm):
    """Verifies synthesis builds context and correctly lists distinct file citations."""
    mock_llm = MagicMock()
    mock_response = MagicMock()
    mock_response.content = "FAISS indexes vectors for semantic searching. (Page 3)"
    mock_llm.invoke.return_value = mock_response
    mock_get_llm.return_value = mock_llm
    
    retrieved_docs = [
        Document(
            page_content="FAISS allows indexing vectors locally.",
            metadata={"source_filename": "architecture.pdf", "page_number": 3}
        ),
        Document(
            page_content="Embeddings represent semantic meaning.",
            metadata={"source_filename": "architecture.pdf", "page_number": 1}
        ),
        Document(
            page_content="ChromaDB is another vector database.",
            metadata={"source_filename": "alternatives.pdf", "page_number": 2}
        )
    ]
    
    results = synthesize_answer("What is FAISS?", retrieved_docs, [])
    
    # Verify answers and citation lists
    assert results["answer"] == "FAISS indexes vectors for semantic searching. (Page 3)"
    assert len(results["citations"]) == 3
    
    # Citations should be sorted by filename and page
    assert results["citations"][0] == {"filename": "alternatives.pdf", "page": 2}
    assert results["citations"][1] == {"filename": "architecture.pdf", "page": 1}
    assert results["citations"][2] == {"filename": "architecture.pdf", "page": 3}
    
    # Confirm LLM was called with formatted context
    mock_llm.invoke.assert_called_once()
    prompt_sent = mock_llm.invoke.call_args[0][0]
    assert "architecture.pdf" in prompt_sent
    assert "alternatives.pdf" in prompt_sent
    assert "FAISS allows indexing" in prompt_sent
