import os
from typing import List, Dict, Any, Tuple
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from config.settings import LLM_MODEL, SYSTEM_PROMPT, CONDENSE_QUESTION_PROMPT
from src.utils import logger

def get_llm() -> ChatGoogleGenerativeAI:
    """
    Initializes and returns the ChatGoogleGenerativeAI model (Gemini 2.5 Flash).
    Reads the GEMINI_API_KEY from environment variables.
    
    Returns:
        ChatGoogleGenerativeAI: Configured LLM.
        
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
        
    logger.info(f"Initializing Google Gemini Chat LLM: {LLM_MODEL}")
    
    return ChatGoogleGenerativeAI(
        model=LLM_MODEL,
        google_api_key=api_key,
        temperature=0.0  # Set temperature to 0.0 to reduce hallucinations and maximize factual consistency
    )

def format_chat_history(chat_history: List[Dict[str, str]]) -> str:
    """
    Formats the raw chat history list into a conversational string format.
    
    Args:
        chat_history (List[Dict[str, str]]): List of turns, where each turn has 'role' and 'content'.
        
    Returns:
        str: Formatted conversational history string.
    """
    formatted_turns = []
    for turn in chat_history:
        role = turn.get("role", "user")
        content = turn.get("content", "")
        if role == "user":
            formatted_turns.append(f"Human: {content}")
        elif role == "assistant":
            formatted_turns.append(f"AI: {content}")
    return "\n".join(formatted_turns)

def condense_query(query: str, chat_history: List[Dict[str, str]], llm: ChatGoogleGenerativeAI) -> str:
    """
    Condenses a follow-up question and the chat history into a standalone search query.
    
    Args:
        query (str): The new question from the user.
        chat_history (List[Dict[str, str]]): List of previous chat history turns.
        llm (ChatGoogleGenerativeAI): The Gemini LLM.
        
    Returns:
        str: The standalone, rephrased query.
    """
    if not chat_history:
        logger.info("No chat history available. Skipping query condensation.")
        return query
        
    logger.info("Chat history found. Rephrasing follow-up question into a standalone query...")
    
    formatted_history = format_chat_history(chat_history)
    prompt = CONDENSE_QUESTION_PROMPT.format(
        chat_history=formatted_history,
        question=query
    )
    
    try:
        response = llm.invoke(prompt)
        condensed = response.content.strip()
        logger.info(f"Original query: '{query}' -> Condensed query: '{condensed}'")
        return condensed
    except Exception as e:
        logger.warning(f"Failed to condense query due to error: {str(e)}. Falling back to original query.")
        return query

def synthesize_answer(
    query: str, 
    retrieved_docs: List[Document], 
    chat_history: List[Dict[str, str]]
) -> Dict[str, Any]:
    """
    Orchestrates context aggregation, compiles prompts, and runs QA synthesis via Gemini.
    
    Args:
        query (str): User's input question.
        retrieved_docs (List[Document]): List of top-K retrieved document chunks from vector DB.
        chat_history (List[Dict[str, str]]): History of the current conversation.
        
    Returns:
        Dict[str, Any]: Dict containing keys:
                        - 'answer': The grounded string response.
                        - 'citations': List of source files and page numbers.
                        - 'sources': Unique string citations formatted.
    """
    llm = get_llm()
    
    # Compile retrieved text chunks with clear demarcations
    context_chunks = []
    citations_set = set()
    
    for doc in retrieved_docs:
        meta = doc.metadata
        filename = meta.get("source_filename", "Unknown")
        page = meta.get("page_number", "Unknown")
        
        # Format individual context blocks
        context_block = f"--- SOURCE FILE: {filename} | PAGE: {page} ---\n{doc.page_content}\n"
        context_chunks.append(context_block)
        
        citations_set.add((filename, page))
        
    full_context = "\n".join(context_chunks)
    
    # Format and create prompts
    prompt_template = PromptTemplate(
        input_variables=["context", "question"],
        template=SYSTEM_PROMPT
    )
    
    # Incorporate context and query
    formatted_prompt = prompt_template.format(
        context=full_context,
        question=query
    )
    
    # Format citations as List[Dict[str, Any]]
    citations_list = [
        {"filename": filename, "page": page} 
        for filename, page in sorted(citations_set, key=lambda x: (x[0], x[1]))
    ]
    
    logger.info("Sending prompt to Gemini for answer synthesis...")
    try:
        response = llm.invoke(formatted_prompt)
        answer = response.content.strip()
        logger.info("Successfully received synthesis response.")
        
        return {
            "answer": answer,
            "citations": citations_list,
            "retrieved_docs": retrieved_docs
        }
    except Exception as e:
        logger.error(f"Failed to synthesize answer via LLM: {str(e)}")
        raise
