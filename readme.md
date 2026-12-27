# On-Device AI Campus Assistant

A local, privacy-first Retrieval-Augmented Generation (RAG) assistant built with **Llama 3.2 (3B)** via Ollama, **ChromaDB**, and **Streamlit**. Runs on-device without paid APIs or cloud data transfer.

- **Document Indexed:** `Updated-AICTE - UG CSE.pdf` (214 pages, Revised Model Curriculum for UG Degree Course in Computer Science & Engineering)
- **Local LLM:** `llama3.2:3b` (< 4B parameters, served locally via Ollama)
- **Embeddings & Vector DB:** `all-MiniLM-L6-v2` + ChromaDB (local persistence)

---

## Quickstart (Under 10 Minutes)

### 1. Install Ollama & Pull Model
Download Ollama from [ollama.com](https://ollama.com). Then run:
```bash
ollama pull llama3.2:3b
```

### 2. Setup Python Environment
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Add Your Document
Place `Updated-AICTE - UG CSE.pdf` inside the `Data/` folder.

### 4. Run the Assistant (Part A)
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser. Every answer includes the exact **page numbers and source passages** retrieved from the PDF.

### 5. Run Evaluation Benchmark (Part B)
```bash
python evaluate.py
```
Outputs `Evaluation/eval_results.csv` with model answers, source pages, response time, and peak script RAM for all 25 test questions (10 easy, 10 hard, 5 unanswerable).

---

## Part B: Evaluation & Before/After Experiment

I ran the 25-question benchmark (`Evaluation/test_questions.csv`) twice on-device, changing only the retrieval depth (`K_RETRIEVAL` from `4` to `2`):

| Metric | Baseline (`k=4`) | Experiment (`k=2`) | Change |
| :--- | :--- | :--- | :--- |
| **Model** | `llama3.2:3b` | `llama3.2:3b` | Same |
| **Avg Response Time** | `21.81 sec` | `6.91 sec` | **~68% faster (~3x speedup)** |
| **Peak RAM (Script)** | `632.35 MB` | `634.79 MB` | Almost unchanged |
| **Manual Accuracy** | `18/25 (72.0%)` | `16/25 (64.0%)` | -8.0% drop |
| **Hallucination Rate** | `3/25 (12.0%)` | `3/25 (12.0%)` | Same |

### 3 Notable Failures & Next Fixes
1. **Truncated Multi-Part Answers (e.g., NEP 2020 Early Exits):** Using `chunk_size=800` split the Appendix-4 section mid-way, causing the model to return the *Certificate in Computer Science* exit option while missing the *BSc in Computer Science* option.
   - **Next Fix:** Increase `chunk_size` to `1200` with `chunk_overlap=200` or use heading-aware markdown chunking.
2. **Dense Table & Multi-Page Synthesis:** Questions requiring summing credits or comparing multiple semesters sometimes retrieved overlapping pages rather than exact summary tables.
   - **Next Fix:** Add a lightweight cross-encoder reranker and table-aware PDF parsing (e.g., `pdfplumber` or Docling).
3. **Unnecessary Context Noise at `k=4`:** Pulling 4 chunks increased prompt length and pushed average latency to `21.81 sec` without always adding relevant facts.
   - **Next Fix:** Use hybrid search (BM25 + vector similarity) with `k=2` or `k=3` to keep latency under 8 seconds while preserving recall.

---

## Part C: Target Private Universities in India

See `University_data/india_private_universities.csv` for the scored list of **25 private universities in India** evaluated across 5 public-data criteria (1–5 scale, max 25):
- **AI Curriculum Focus**
- **Research & Labs**
- **Industry Tie-ups**
- **Digital Infrastructure**
- **Campus Scale**

Top 5 highest-scoring institutions: **BITS Pilani (25)**, **VIT Vellore (24)**, **MAHE Manipal (24)**, **Thapar Institute (23)**, and **SRMIST (23)**.

---

## Project Structure
```text
AI campus assistant/
├── Data/
│   └── Updated-AICTE - UG CSE.pdf
├── Evaluation/
│   ├── test_questions.csv
│   ├── eval_results_baseline_k4.csv
│   └── eval_results_k2.csv
├── University_data/
│   └── india_private_universities.csv
├── app.py
├── evaluate.py
├── requirements.txt
├── PITCH_SCRIPT.md
├── ONE_PAGE_NOTE.md
└── readme.md
```