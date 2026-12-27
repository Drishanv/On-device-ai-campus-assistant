# Project Note: Tools, Time Spent & Week-One Plan

## Tools Used
- **LLM (On-Device):** Llama 3.2 (3B parameters) served locally via Ollama
- **Embeddings:** `all-MiniLM-L6-v2` (Sentence-Transformers)
- **Vector Database:** ChromaDB (local persistence)
- **Framework & UI:** LangChain, Streamlit, PyPDF
- **Benchmarking:** Pandas, `psutil`

## Time Spent
- Setup & Local RAG Pipeline (Part A): ~2 hours
- Test Dataset Creation & Benchmarking (Part B): ~2 hours
- University Scoring Sheet (Part C): ~1 hour
- Pitch Script & Documentation (Part D): ~1 hour

## What I Would Build in Week One With You
1. **Multi-document Ingestion:** Expand from a single PDF to ingest entire departmental folders (PDFs, DOCX, policy handbooks).
2. **Role-Based Access Control:** Ensure students only query public syllabi while admins can query internal policy docs.
3. **Automated Citation Verification:** Add a lightweight post-check to highlight exact sentences inside the rendered PDF viewer.