import streamlit as st
import os
import shutil
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

from config.settings import (
    UPLOAD_DIR,
    INDEX_DIR,
    MAX_FILE_SIZE_MB,
    TOP_K
)
from src.utils import logger
from src.pdf_processor import extract_pages
from src.chunker import split_pages
from src.embedding_client import get_embedding_model
from src.vector_store import append_to_vector_store, similarity_search
from src.rag_engine import condense_query, synthesize_answer, get_llm

# Initialize session state variables
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "processed_files" not in st.session_state:
    st.session_state.processed_files = []
if "embedding_model" not in st.session_state:
    st.session_state.embedding_model = None
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "llm_model" not in st.session_state:
    st.session_state.llm_model = None

# Custom Page Setup
st.set_page_config(
    page_title="Gemini PDF Chat RAG",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Styling
st.markdown("""
<style>
    /* Primary brand colors and backgrounds */
    .reportview-container {
        background: #0F172A;
    }
    
    /* Elegant Title and Header styling */
    .main-title {
        font-family: 'Outfit', 'Inter', sans-serif;
        background: linear-gradient(90deg, #38BDF8 0%, #818CF8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.8rem;
        font-weight: 800;
        margin-bottom: 0.2rem;
    }
    
    .subtitle {
        color: #94A3B8;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    
    /* Card aesthetics */
    .stAlert {
        border-radius: 12px;
        border: 1px solid #334155;
    }
    
    .card-active-files {
        background-color: #1E293B;
        border-radius: 10px;
        padding: 15px;
        border: 1px solid #334155;
        margin-bottom: 10px;
    }
    
    .file-badge {
        display: inline-block;
        background-color: #38BDF8;
        color: #0F172A;
        font-size: 0.8rem;
        font-weight: bold;
        padding: 3px 8px;
        border-radius: 15px;
        margin: 3px;
    }
    
    /* Citations custom CSS */
    .citation-container {
        background-color: #1E293B;
        border-left: 4px solid #818CF8;
        padding: 10px 15px;
        border-radius: 0px 8px 8px 0px;
        margin-top: 10px;
        margin-bottom: 15px;
        font-size: 0.9rem;
    }
    
    .citation-title {
        font-weight: 700;
        color: #818CF8;
        margin-bottom: 5px;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    .citation-item {
        color: #E2E8F0;
        margin-bottom: 3px;
    }
    
</style>
""", unsafe_allow_html=True)

def handle_reset():
    """Resets the vector database and conversation history."""
    st.session_state.chat_history = []
    st.session_state.processed_files = []
    st.session_state.vector_store = None
    
    # Clean up uploaded directories and stored vector index
    if UPLOAD_DIR.exists():
        shutil.rmtree(UPLOAD_DIR)
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    if INDEX_DIR.exists():
        shutil.rmtree(INDEX_DIR)
        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        
    st.toast("Application state successfully reset!", icon="🔄")
    st.rerun()

# Sidebar Layout
with st.sidebar:
    st.markdown("<h2 style='color: #38BDF8;'>🔧 Document Hub</h2>", unsafe_allow_html=True)
    st.write("Upload your documents to populate the RAG vector store.")
    
    # Google API Key warning if not in environment
    if not os.getenv("GEMINI_API_KEY"):
        st.error("⚠️ GEMINI_API_KEY is not set. Please set it in your `.env` file to start using the application.")
        
    # File Uploader
    uploaded_files = st.file_uploader(
        "Upload PDF files", 
        type=["pdf"], 
        accept_multiple_files=True,
        help=f"Upload one or multiple PDFs. Max file size: {MAX_FILE_SIZE_MB}MB each."
    )
    
    # Process files if uploaded
    if uploaded_files:
        files_to_process = []
        for f in uploaded_files:
            if f.name not in st.session_state.processed_files:
                files_to_process.append(f)
                
        if files_to_process:
            with st.status("Processing and indexing documents...", expanded=True) as status_box:
                try:
                    # Lazy init embedding model
                    if not st.session_state.embedding_model:
                        st.session_state.embedding_model = get_embedding_model()
                    
                    for f in files_to_process:
                        # 1. Save uploaded file to local disk
                        status_box.update(label=f"Saving {f.name}...")
                        temp_path = UPLOAD_DIR / f.name
                        with open(temp_path, "wb") as buffer:
                            buffer.write(f.getbuffer())
                            
                        # 2. Extract raw pages text
                        status_box.update(label=f"Extracting text from {f.name}...")
                        pages = extract_pages(temp_path)
                        
                        # 3. Create overlapping text chunks
                        status_box.update(label=f"Splitting {f.name} into chunks...")
                        chunks = split_pages(pages)
                        
                        # 4. Generate embeddings and update FAISS index
                        status_box.update(label=f"Generating embeddings & updating FAISS index for {f.name}...")
                        st.session_state.vector_store = append_to_vector_store(
                            chunks, 
                            st.session_state.embedding_model, 
                            INDEX_DIR
                        )
                        
                        st.session_state.processed_files.append(f.name)
                        st.toast(f"Successfully indexed {f.name}!", icon="✅")
                        
                    status_box.update(label="All documents processed and indexed successfully!", state="complete")
                except Exception as e:
                    status_box.update(label=f"Error processing documents: {str(e)}", state="error")
                    st.error(f"Failed to process files. Error: {str(e)}")
                    
    # Active Files Panel
    if st.session_state.processed_files:
        st.markdown("---")
        st.markdown("<h3 style='color: #818CF8;'>Indexed Documents</h3>", unsafe_allow_html=True)
        st.markdown("<div class='card-active-files'>", unsafe_allow_html=True)
        for fn in st.session_state.processed_files:
            st.markdown(f"<span class='file-badge'>📄 {fn}</span>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
        # Reset Button
        st.button("Clear Vector DB & History", on_click=handle_reset, type="primary", use_container_width=True)
    else:
        st.info("No documents uploaded yet. Please upload a PDF to begin.")
        
    st.markdown("---")
    st.markdown("""
    **Tech Stack Info:**
    * Embeddings: `gemini-embedding-001`
    * Generator: `gemini-2.5-flash`
    * Vector Store: `FAISS`
    * Parser: `pdfplumber`
    """)

# Main Chat View
st.markdown("<div class='main-title'>Gemini PDF Chat RAG</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Interact with your PDF documents securely using local FAISS embeddings and Google Gemini API</div>", unsafe_allow_html=True)

# Instantiate models if they are not set up, but we have an API key and processed files
if os.getenv("GEMINI_API_KEY") and st.session_state.processed_files:
    if not st.session_state.embedding_model:
        try:
            st.session_state.embedding_model = get_embedding_model()
        except Exception as e:
            st.error(f"Error loading embedding model: {str(e)}")
            
    if not st.session_state.vector_store:
        try:
            # Attempt loading index from local storage if exists
            st.session_state.vector_store = append_to_vector_store([], st.session_state.embedding_model, INDEX_DIR)
        except Exception as e:
            logger.info("No local index found or error loading, waiting for user uploads.")

# Render Chat History
for turn in st.session_state.chat_history:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])
        # If there are citations for the assistant response, render them nicely
        if turn["role"] == "assistant" and turn.get("citations"):
            citations_html = "<div class='citation-container'>"
            citations_html += "<div class='citation-title'>Source Citations:</div>"
            for cite in turn["citations"]:
                citations_html += f"<div class='citation-item'>📍 {cite['filename']} (Page {cite['page']})</div>"
            citations_html += "</div>"
            st.markdown(citations_html, unsafe_allow_html=True)

# User Query input
if prompt := st.chat_input("Ask a question about your uploaded documents..."):
    # Display user question
    st.chat_message("user").markdown(prompt)
    
    # Save user turn to chat history
    st.session_state.chat_history.append({"role": "user", "content": prompt})
    
    # Ensure database contains index
    if not st.session_state.vector_store:
        with st.chat_message("assistant"):
            err_msg = "Please upload at least one PDF document before asking questions."
            st.error(err_msg)
            st.session_state.chat_history.append({"role": "assistant", "content": err_msg})
    else:
        with st.chat_message("assistant"):
            # Interactive response generation spinner
            with st.spinner("Analyzing document database..."):
                try:
                    # Initialize LLM
                    if not st.session_state.llm_model:
                        st.session_state.llm_model = get_llm()
                        
                    # 1. Condense follow-up question using conversation history
                    condensed_query_text = condense_query(
                        prompt,
                        st.session_state.chat_history[:-1], # Exclude the user's latest turn which was just added
                        st.session_state.llm_model
                    )
                    
                    # 2. Similarity search in FAISS using the condensed query
                    retrieved_chunks = similarity_search(
                        st.session_state.vector_store,
                        condensed_query_text,
                        k=TOP_K
                    )
                    
                    if not retrieved_chunks:
                        response_text = "I couldn't find any relevant chunks in the database to answer your question."
                        st.write(response_text)
                        st.session_state.chat_history.append({
                            "role": "assistant", 
                            "content": response_text
                        })
                    else:
                        # 3. Aggregating context, structuring prompt, and invoking LLM
                        synthesis_result = synthesize_answer(
                            condensed_query_text,
                            retrieved_chunks,
                            st.session_state.chat_history[:-1]
                        )
                        
                        answer = synthesis_result["answer"]
                        citations = synthesis_result["citations"]
                        
                        # 4. Display response content
                        st.markdown(answer)
                        
                        # 5. Display citations
                        citations_html = "<div class='citation-container'>"
                        citations_html += "<div class='citation-title'>Source Citations:</div>"
                        for cite in citations:
                            citations_html += f"<div class='citation-item'>📍 {cite['filename']} (Page {cite['page']})</div>"
                        citations_html += "</div>"
                        st.markdown(citations_html, unsafe_allow_html=True)
                        
                        # Display raw chunks in collapsible expander (helpful for debug/transparency)
                        with st.expander("🔍 Debug: View Retrieved Context Chunks"):
                            for idx, doc in enumerate(retrieved_chunks):
                                st.markdown(f"**Chunk {idx+1} | {doc.metadata.get('source_filename')} (Page {doc.metadata.get('page_number')})**")
                                st.code(doc.page_content, language="text")
                                st.markdown("---")
                                
                        # Save assistant response along with citations
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": answer,
                            "citations": citations
                        })
                except Exception as e:
                    logger.error(f"Error during response synthesis: {str(e)}")
                    err_msg = f"An error occurred while synthesizing the response: {str(e)}"
                    st.error(err_msg)
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": err_msg
                    })
