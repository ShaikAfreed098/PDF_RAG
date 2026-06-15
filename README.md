# Production-Ready PDF Chat RAG Application

A modular, production-ready Retrieval-Augmented Generation (RAG) web application built from scratch in Python. This system allows users to upload multiple PDF documents, indices them in a local FAISS vector database using Google Gemini `gemini-embedding-001` embeddings, and enables conversational QA with memory and strict source citations using `gemini-2.5-flash`.

---

## System Architecture

```mermaid
flowchart TD
    subgraph Frontend [Streamlit UI]
        Upload[Upload PDFs]
        Chat[Chat Interface]
    end

    subgraph Parsing [Parsing & Chunking]
        pdfp[pdfplumber Reader]
        split[Recursive Character Splitter]
    end

    subgraph Embedding_DB [Embedding & Vector DB]
        embed[gemini-embedding-001]
        faiss[FAISS Database]
    end

    subgraph Core_RAG [RAG Orchestration]
        condense[Query Condensation]
        sys_prompt[Prompt Assembly]
        llm[gemini-2.5-flash QA]
    end

    Upload -->|Local File Path| pdfp
    pdfp -->|Page Text + Metadata| split
    split -->|Documents| embed
    embed -->|Dense Vectors| faiss
    
    Chat -->|User Message| condense
    condense -->|Standalone Search| faiss
    faiss -->|Top K=5 Similar Documents| sys_prompt
    sys_prompt -->|Context + Query| llm
    llm -->|Synthesized Response & Citations| Chat
```

### RAG Data Pipeline Workflow
1. **Document Ingestion**: Multi-page PDF uploads are saved to disk under `data/uploads/`.
2. **Text Extraction**: The `pdfplumber` engine processes files page-by-page, outputting structured page maps.
3. **Semantic Chunking**: Pages are partitioned into chunks of 800 characters with 100 character overlaps. Chunks maintain metadata maps pointing to the exact page number and parent file.
4. **Vector Generation**: Text chunks are embedded into 3072-dimensional dense vectors using Google's `gemini-embedding-001` API.
5. **FAISS Storage**: Chunks and vectors are stored in a local FAISS index, which is saved locally under `data/faiss_index/`.
6. **Query Processing & Retrieval**:
   - The user inputs a message. If chat history is present, the message is rephrased (condensed) into a standalone query.
   - The standalone query is embedded and searched against the FAISS index (Top K=5).
7. **Synthesis**: The LLM (`gemini-2.5-flash`) aggregates the retrieved chunks, applies system instructions to block hallucinations, synthesizes the answer, and explicitly references citations.

---

## Folder Structure

```
c:/PDF_RAG/
├── .env.example            # Environment variables template
├── .gitignore              # Files to ignore in git control
├── README.md               # Master system documentation
├── requirements.txt        # Virtual environment dependencies
├── app.py                  # Streamlit application UI & entry point
├── config/
│   ├── __init__.py
│   └── settings.py         # Global variables, model names, and system prompts
├── src/
│   ├── __init__.py
│   ├── chunker.py          # Handles text splitting and metadata creation
│   ├── embedding_client.py # Instantiates Gemini Embedding API
│   ├── pdf_processor.py    # Extracts text page-by-page from PDFs
│   ├── rag_engine.py       # Query condensation and LLM synthesis
│   ├── utils.py            # Logger creation and file validation limits
│   └── vector_store.py     # FAISS creation, saving, reloading, and similarity searches
└── tests/
    ├── __init__.py
    ├── generate_test_pdf.py # Helper script programmatically generating test PDFs
    ├── test_chunker.py      # Unit tests for text splitting
    ├── test_pdf_processor.py# Unit tests for pdf extraction
    ├── test_rag_engine.py   # Mock unit tests for RAG orchestration logic
    └── test_vector_store.py # Mock unit tests for local FAISS operations
```

---

## File Documentation & Code Rationale

### 1. [settings.py](file:///c:/PDF_RAG/config/settings.py)
* **Purpose**: Centralizes constants, system instructions, and file parameters to prevent hardcoding across multiple modules.
* **Methods/Variables**:
  * `CHUNK_SIZE` (800) and `CHUNK_OVERLAP` (100): Used for text division.
  * `MAX_FILE_SIZE_MB` (10): Safe buffer for Streamlit memory limits.
  * `EMBEDDING_MODEL` and `LLM_MODEL`: Defines specific Google Gemini models.
  * `SYSTEM_PROMPT` & `CONDENSE_QUESTION_PROMPT`: Instructs the LLM on context grounding and query rephrasing.
* **Data Structures**: Standard Python primitive types (integers, strings, sets, Path objects).
* **Rationale**: Decoupling settings from logic makes modifying models, thresholds, or system prompts simple and maintains configurations clean.

### 2. [pdf_processor.py](file:///c:/PDF_RAG/src/pdf_processor.py)
* **Purpose**: Extracts raw text from PDFs on a page-by-page level to track correct citation metadata.
* **Methods**:
  * `extract_pages(file_path: Path) -> List[Dict[str, Any]]`: Parses text per page.
* **Data Structures**: Returns a list of dictionaries with keys `source_filename`, `page_number`, and `text`.
* **Rationale**: `pdfplumber` was chosen over other libraries due to its accurate text layout extraction and ability to recognize tables.

### 3. [chunker.py](file:///c:/PDF_RAG/src/chunker.py)
* **Purpose**: Segments extracted pages into digestible chunks for the LLM's context window.
* **Methods**:
  * `split_pages(pages: List[Dict[str, Any]]) -> List[Document]`: Iterates over page dicts, chunks text, and preserves page mapping.
* **Data Structures**: Returns a list of LangChain `Document` objects containing chunk content and a metadata dictionary.
* **Rationale**: Using the standard LangChain `Document` format ensures compatibility with downstream vector database insertion mechanisms.

### 4. [embedding_client.py](file:///c:/PDF_RAG/src/embedding_client.py)
* **Purpose**: Connects to the Gemini Embedding API.
* **Methods**:
  * `get_embedding_model() -> GoogleGenerativeAIEmbeddings`: Instantiates the API client.
* **Data Structures**: LangChain `GoogleGenerativeAIEmbeddings` class instance.
* **Rationale**: Using the `GoogleGenerativeAIEmbeddings` class handles API request batching, rate-limiting, and error handling out-of-the-box.

### 5. [vector_store.py](file:///c:/PDF_RAG/src/vector_store.py)
* **Purpose**: Manages FAISS vector indexes.
* **Methods**:
  * `create_vector_store()`: Builds index from docs.
  * `save_vector_store()`: Writes binary files locally.
  * `load_vector_store()`: Restores index from disk.
  * `append_to_vector_store()`: Incrementally adds pages to the existing database (crucial for multi-PDF handling).
  * `similarity_search()`: Performs metric calculations to match questions to chunks.
* **Data Structures**: FAISS index objects, standard float arrays, lists of matching LangChain `Document` instances.
* **Rationale**: FAISS is selected for local development because it performs in-memory query processing very fast without needing external docker servers or host connections.

### 6. [rag_engine.py](file:///c:/PDF_RAG/src/rag_engine.py)
* **Purpose**: Orchestrates context assembly, query history rephrasing, and LLM text generation.
* **Methods**:
  * `get_llm()`: Connects to `gemini-2.5-flash`.
  * `format_chat_history()`: Formats history turns into conversational strings.
  * `condense_query()`: Uses Gemini to turn follow-up inputs into standalone questions.
  * `synthesize_answer()`: Aggregates context, runs Gemini, and compiles distinct citations.
* **Data Structures**: Lists of history maps (`role` and `content`), LangChain PromptTemplates, result dictionaries.
* **Rationale**: Keeps LLM processing separate from the frontend, ensuring the backend logic can be tested in isolation.

### 7. [app.py](file:///c:/PDF_RAG/app.py)
* **Purpose**: Streamlit user interface.
* **Methods**:
  * Streamlit widgets for uploading documents, layout columns, status overlays, state managers, and a modern chat dialog container.
* **Data Structures**: Streamlit `session_state` storage keys for maintaining session history, processed files, and the active database index.
* **Rationale**: Streamlit provides rapid UI prototyping in pure Python while keeping layout design clean.

---

## Setup & Running Locally

### Prerequisites
* Python 3.10 or higher.
* A Google Gemini API Key (Get one from [Google AI Studio](https://aistudio.google.com/)).

### Installation Steps

1. **Clone or Navigate to the Directory**:
   ```bash
   cd c:/PDF_RAG
   ```

2. **Create a Python Virtual Environment**:
   ```bash
   python -m venv venv
   ```

3. **Activate the Virtual Environment**:
   * **PowerShell**:
     ```powershell
     .\venv\Scripts\Activate.ps1
     ```
   * **Command Prompt**:
     ```cmd
     .\venv\Scripts\activate.bat
     ```
   * **Linux/macOS**:
     ```bash
     source venv/bin/activate
     ```

4. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

5. **Configure Environment Variables**:
   Create a `.env` file in the root directory:
   ```bash
   cp .env.example .env
   ```
   Open the `.env` file and insert your Google Gemini API Key:
   ```env
   GEMINI_API_KEY=AIzaSyYourGeminiApiKeyHere
   ```

6. **Run the Streamlit Application**:
   ```bash
   streamlit run app.py
   ```
   The application will open automatically in your browser at `http://localhost:8501`.

---

## Running Tests

Automated pytest verification tests are located under `tests/`.

To run the test suite, ensure the virtual environment is activated and execute:
```bash
python -m pytest
```

---

## Deployment Instructions

### 1. Streamlit Community Cloud (Easiest)
* Push your code to a public GitHub repository.
* Visit [share.streamlit.io](https://share.streamlit.io/) and log in with GitHub.
* Click **New app**, select your repository, branch, and `app.py` as the entry file.
* In **Advanced settings**, add your secret keys under the environment fields:
  ```toml
  GEMINI_API_KEY = "AIzaSy..."
  ```
* Deploy.

### 2. Render / Railway (Docker Deployment)
* Add a `Dockerfile` to package python and project dependencies.
* Build setting: `streamlit run app.py --server.port 8080 --server.address 0.0.0.0`
* Add `GEMINI_API_KEY` to the environment variables section in Render/Railway dashboard.
* Expose port `8080` to route incoming web traffic.

### 3. Virtual Private Server (VPS) / EC2
* Clone codebase to VPS.
* Create systemd services to run Streamlit in the background:
  ```ini
  [Unit]
  Description=Streamlit PDF RAG App
  After=network.target

  [Service]
  User=ubuntu
  WorkingDirectory=/home/ubuntu/PDF_RAG
  ExecStart=/home/ubuntu/PDF_RAG/venv/bin/streamlit run app.py --server.port 8501
  Restart=always

  [Install]
  WantedBy=multi-user.target
  ```
* Configure Nginx as a reverse proxy on port 80 to route traffic to local port `8501`.
* Add SSL support using Certbot (Let's Encrypt).

---

## Security Guidelines

1. **API Key Isolation**: Never commit the `.env` file to git. Ensure it is explicitly ignored in `.gitignore`.
2. **File Size Filter**: The app enforces a `10MB` limit inside `settings.py` and `utils.py` to prevent denial-of-service (DoS) attempts that try to exhaust server RAM during text parsing.
3. **Safe File Validation**: Restrict uploads strictly to `.pdf` extensions. Reject scripts, executables, or compressed packages.
4. **Local FAISS Protection**: Set `allow_dangerous_deserialization=True` ONLY for local, trusted FAISS index files on disk. Do not load untrusted FAISS picklegroups from public URLs.

---

## Future Scalability Upgrades

To scale this prototype to support thousands of active concurrent users:

```
[React Frontend] <---> [FastAPI Backend Router] <---> [Cloud Storage (S3)]
                             |
                      [Qdrant / Pinecone]
```

1. **FastAPI Backend Migration**:
   - Replace the Streamlit backend logic with standard RESTful APIs written in FastAPI.
   - Run FastAPI with asynchronous ASGI servers (Uvicorn/Gunicorn) to handle concurrent file uploads and queries.
2. **React/Next.js Frontend**:
   - Build a custom chat user interface in React or Next.js to provide a fast, client-side rendered experience.
3. **Production Vector Database (Qdrant / Pinecone)**:
   - Replace local FAISS file-storage with a managed, cloud-hosted vector database like Qdrant or Pinecone.
   - Enables multi-user tenancy, namespace filtering, and indexing millions of document chunks.
4. **Cloud Document Storage**:
   - Upload PDF files directly to Google Cloud Storage or AWS S3 and save metadata URLs instead of writing to local VPS disk directories.
5. **Multi-User Authentication**:
   - Implement JWT-based user authorization with OAuth2 (using Auth0, Firebase, or Supabase).
   - Filter query retrievals using user identity mappings so users can only access their own uploaded files.
