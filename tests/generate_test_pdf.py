from fpdf import FPDF
from pathlib import Path

def generate_sample_pdf(output_path: Path):
    """Generates a standard 3-page sample PDF for RAG verification."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    
    # Page 1
    pdf.add_page()
    pdf.set_font("helvetica", "B", 16)
    pdf.cell(40, 10, "RAG Project Goal Description")
    pdf.ln(20)
    pdf.set_font("helvetica", "", 12)
    pdf.multi_cell(0, 10, (
        "The primary project goal is to construct a production-ready PDF Chat RAG application from scratch. "
        "The application will ingest local documents, break them down into chunks, index them, "
        "and generate grounded completions using context retrieval pipelines. The user experience is prioritized "
        "by introducing conversational styling, source citations, and transparent query logs."
    ))
    
    # Page 2
    pdf.add_page()
    pdf.set_font("helvetica", "B", 16)
    pdf.cell(40, 10, "RAG Engine Technology Stack")
    pdf.ln(20)
    pdf.set_font("helvetica", "", 12)
    pdf.multi_cell(0, 10, (
        "The system uses Google Gemini models for embeddings and response synthesis. "
        "Specifically, it utilizes models/gemini-embedding-001 to represent text segments in high-dimensional vector spaces "
        "and gemini-2.5-flash as the generative model to synthesize final grounded answers. "
        "These selections provide the optimal balance between cost, latency, and high-fidelity logical execution."
    ))
    
    # Page 3
    pdf.add_page()
    pdf.set_font("helvetica", "B", 16)
    pdf.cell(40, 10, "Vector DB and Storage Architecture")
    pdf.ln(20)
    pdf.set_font("helvetica", "", 12)
    pdf.multi_cell(0, 10, (
        "FAISS (Facebook AI Similarity Search) is used as the default vector store database. "
        "It allows fast nearest-neighbor searches in-memory and stores the document slices in binary files. "
        "Alternatively, ChromaDB can be configured as a secondary vector store. "
        "The chunk metadata preserves the source page number and filename, ensuring exact citation lookups."
    ))
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(output_path))
    print(f"Generated sample PDF at: {output_path}")

if __name__ == "__main__":
    test_pdf_path = Path(__file__).resolve().parent / "sample_test_doc.pdf"
    generate_sample_pdf(test_pdf_path)
