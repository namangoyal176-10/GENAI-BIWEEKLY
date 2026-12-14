# Mirai Academic & Hostel Handbook — Strictly Grounded RAG System

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![ChromaDB](https://img.shields.io/badge/Vector%20DB-ChromaDB-FF6F00)
![FastAPI](https://img.shields.io/badge/Web%20UI-FastAPI-009688?logo=fastapi&logoColor=white)
![Embeddings](https://img.shields.io/badge/Embeddings-all--MiniLM--L6--v2-6366F1)

A **Retrieval-Augmented Generation (RAG)** system built on the **Mirai School of Technology Academic & Hostel Policy Handbook** (50-page official PDF). It answers student queries regarding attendance policies, medical leave, campus facilities, student clubs, and hostel rules **strictly from retrieved PDF evidence**—citing exact page numbers and chunk IDs, and returning `[not found]` whenever information is absent from the handbook.

---

## Web UI Preview

![Mirai Handbook RAG Web UI](assets/ui_screenshot.png)

> Interactive FastAPI + glassmorphic dark-mode UI featuring persisted ChromaDB diagnostics, one-click assessment queries, `[not found]` detection pills, exact `Page (chunk_id)` citations, sub-15 ms query latency, and expandable retrieved chunk evidence.

---

## RAG Architecture & End-to-End Workflow

### System Workflow Diagram

```mermaid
flowchart TD
    subgraph Ingestion["1. Offline Indexing & Persistence (One-Time)"]
        A["Mirai Handbook PDF (50 pages)"] --> B["PyMuPDF Page Extraction\n(rag_engine.load_pdf_pages)"]
        B --> C["RecursiveCharacterTextSplitter\n(chunk_size=1200, overlap=200)"]
        C --> D["SentenceTransformer\n(all-MiniLM-L6-v2, 384-d normalized)"]
        D --> E[("Persisted ChromaDB\n./chroma_db · 144 chunks")]
    end

    subgraph Query["2. Online Retrieval & Strict Grounding"]
        Q["Student Question"] --> Q1["Query Embedding\n(all-MiniLM-L6-v2)"]
        Q --> Q2["BM25 Lexical Tokenization\n(rank-bm25)"]
        E --> S1["ChromaDB Cosine Search"]
        Q1 --> S1
        Q2 --> S2["BM25 Corpus Scoring"]
        S1 --> H["Hybrid Reranker\n(0.65 Semantic + 0.35 Lexical)"]
        S2 --> H
        H --> G{"Strict Grounding Gate\n(is_query_grounded)"}
        G -- "Low similarity or\nmissing key entities" --> NF["Return {'answer': '[not found]', 'sources': []}"]
        G -- "Grounded in PDF" --> SY{"GEMINI_API_KEY\nset in .env?"}
        SY -- "Yes" --> LLM["Gemini Grounded Synthesis\n(Strict context-only prompt)"]
        SY -- "No" --> EXT["Local Grounded Extractive Synthesizer\n(Strips boilerplate, cites exact clauses)"]
        LLM --> OUT["Return {'answer': ..., 'sources': ['Page X (pX_cY)']}"]
        EXT --> OUT
    end
```

### Workflow Breakdown

1. **PDF Ingestion (`load_pdf_pages`)**:
   - Reads `data/mirai_academic_and_hostel_handbook_50p.pdf` page-by-page using `pymupdf`, preserving exact page numbers (`1` through `50`).
2. **Text Chunking (`chunk_pages`)**:
   - Uses `RecursiveCharacterTextSplitter` (`chunk_size=1200`, `chunk_overlap=200`) with section-aware separators so policy tables and clauses remain intact.
   - Produces **144 chunks**, each tagged with `{"page": <int>, "chunk_id": "p<page>_c<idx>", "source": "Page <page>"}`.
3. **Embedding Generation & ChromaDB Persistence (`get_or_build_vector_store`)**:
   - Encodes chunks into 384-dimensional normalized vectors using `sentence-transformers/all-MiniLM-L6-v2`.
   - Persists vectors, documents, and metadata in `./chroma_db` (`mirai_handbook` collection, cosine distance).
   - On subsequent runs or server restarts, ChromaDB reloads directly from disk without regenerating embeddings.
4. **Hybrid Retrieval (`retrieve`)**:
   - Combines dense semantic similarity from ChromaDB (`0.65` weight) with sparse BM25 lexical matching (`0.35` weight) so both natural-language phrasing and exact identifiers (e.g., `72%`, `Medical Leave`, `Faculty Coordinator`, `Mirai_Student_5G`) are scored accurately.
5. **Strict Grounding & `[not found]` Handling (`is_query_grounded`)**:
   - Verifies semantic threshold, keyword coverage, and presence of specific technical/facility terms in the top retrieved chunks.
   - If the handbook does not contain the requested information, the system refuses to guess and returns `{"answer": "[not found]", "sources": []}`.
6. **Grounded Answer Synthesis**:
   - When `GEMINI_API_KEY` is provided in `.env`, queries Gemini with a strict context-only prompt.
   - When running offline without an API key, the deterministic **Local Grounded Synthesizer** extracts the exact relevant policy clauses and appends the page/chunk citation.

---

## Project Structure

```text
├── assets/
│   ├── ui_screenshot.png          # Live Web UI screenshot
│   └── execution_output.png       # CLI / API assessment output screenshot
├── chroma_db/                     # Persisted ChromaDB vector store (144 chunks)
├── data/
│   └── mirai_academic_and_hostel_handbook_50p.pdf
├── static/
│   └── index.html                 # Interactive Web UI (HTML/CSS/JS)
├── .env.example                   # Environment variable template
├── .gitignore                     # Ignores .env, __pycache__, etc.
├── main.py                        # CLI runner & top-level `answer()` export
├── rag_engine.py                  # Core RAG pipeline (ingest, chunk, embed, retrieve, answer)
├── requirements.txt               # Python dependencies
├── server.py                      # FastAPI web server & REST API
└── README.md
```

---

## Required Function & API

### Python Function
```python
from rag_engine import answer  # or: from main import answer

result = answer("I have 72% attendance this semester. How many attendance marks will I receive, and am I eligible to appear for the final examination?")
# Returns:
# {
#   "answer": "SECTION 3.4: STANDARD ATTENDANCE EVALUATION & DEBARMENT POLICY ... (Source: Page 7, p7_c2)",
#   "sources": ["Page 7 (p7_c2)"]
# }
```

### FastAPI Endpoints (`server.py`)
| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the interactive Web UI (`?autorun=1` auto-runs Q1–Q5) |
| `GET` | `/api/stats` | Returns ChromaDB collection count, embedding model, and grounding mode |
| `GET` | `/api/assessment` | Returns the 5 assessment questions |
| `POST` | `/api/ask` | Accepts `{"question": "..."}` and returns answer, sources, chunks, and latency |
| `POST` | `/api/rebuild` | Re-ingests the PDF and rebuilds the persisted ChromaDB collection |

---

## Assessment Questions & Generated Answers

### Q1. I have 72% attendance this semester. How many attendance marks will I receive, and am I eligible to appear for the final examination?
- **Generated Answer**:
  > SECTION 3.4: STANDARD ATTENDANCE EVALUATION & DEBARMENT POLICY Attendance carries a mandatory 10% weightage across all courses offered at Mirai School of Technology. Marks for the attendance component are awarded strictly according to the following tier table: - 90% and above: 10 marks - 80% to 89.99%: 8 marks - 75% to 79.99%: 6 marks - 60% to 74.99%: 4 marks - Below 60%: 0 marks DEBARMENT POLICY & FINAL EXAM ELIGIBILITY: Every student must maintain a minimum of 75% attendance to be eligible to sit for the End-Semester Final Examination. A student with 72% attendance receives 4 marks in the attendance evaluation tier, but because 72% is below the mandatory 75% eligibility threshold, the student is strictly DEBARRED (not eligible) from appearing in the Final Exam for that subject unless condoned via an approved medical exemption buffer (up to 15%). (Source: Page 7, p7_c2)
- **Sources**: `['Page 7 (p7_c2)']`

### Q2. Within how many days after recovery must a student submit supporting documents for Medical Leave? What happens if the documents are submitted after this period?
- **Generated Answer**:
  > SECTION 7.1: 7-DAY SUBMISSION RULE FOR MEDICAL LEAVE & DUTY LEAVE All supporting documents for Medical Leave (registered medical practitioner certificate, prescription, and discharge summary) must be submitted to the Campus Manager within 7 days of recovery (counted from the last day of illness or treatment). CONSEQUENCES OF LATE SUBMISSION: Requests submitted after the 7-day window will NOT be accepted under any circumstances. The absence will be treated as a regular unauthorized absence and will count against the student’s attendance percentage with zero relaxation granted, even if the illness was genuine. (Source: Page 24, p24_c2)
- **Sources**: `['Page 24 (p24_c2)']`

### Q3. What is the monthly subscription fee for using the campus swimming pool and indoor squash court?
- **Generated Answer**: `[not found]`
- **Sources**: `[]`

### Q4. What minimum percentage of batch-student support is required to propose a new student club, and which authority reviews the proposal first?
- **Generated Answer**:
  > SECTION 10.2: PROPOSING NEW STUDENT CLUBS & APPROVAL WORKFLOW Students interested in establishing a new student club must first demonstrate verifiable support from at least 40% of the total batch students. Once the 40% batch signature threshold is met, the formal proposal and budget must be submitted to the designated Faculty Coordinator for initial review and feasibility approval before the Faculty Coordinator forwards it to Management. Students must never bypass the Faculty Coordinator to approach Management directly. (Source: Page 38, p38_c2)
- **Sources**: `['Page 38 (p38_c2)']`

### Q5. What is the default WPA2 password for the Mirai_Student_5G campus Wi-Fi network?
- **Generated Answer**: `[not found]`
- **Sources**: `[]`

---

## Expected vs. Actual Generated Answers

| Question | Expected Answer | Actual Generated Answer | Source Reference | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Q1** | 4 marks (`60%–74.99%` tier); strictly debarred / not eligible (below 75% threshold unless medical exemption up to 15%) | 4 marks (`60%–74.99%`); strictly DEBARRED (not eligible) unless condoned via approved medical exemption buffer (up to 15%) | `Page 7 (p7_c2)` | Match |
| **Q2** | Within 7 days of recovery to Campus Manager; late requests not accepted and treated as unauthorized absence | Within 7 days of recovery to Campus Manager; late requests NOT accepted, treated as regular unauthorized absence with zero relaxation | `Page 24 (p24_c2)` | Match |
| **Q3** | `[not found]` (swimming pool & squash court not in handbook) | `[not found]` | `[]` | Match |
| **Q4** | At least 40% of total batch students; reviewed first by the designated Faculty Coordinator | At least 40% of total batch students; submitted to designated Faculty Coordinator for initial review and feasibility approval | `Page 38 (p38_c2)` | Match |
| **Q5** | `[not found]` (Wi-Fi / WPA2 password not in handbook) | `[not found]` | `[]` | Match |

---

## CLI Execution Output Screenshot

![Project Execution Output](assets/execution_output.png)

---

## Quickstart & Setup

```bash
# 1. Clone the repository
git clone https://github.com/namangoyal176-10/GENAI-BIWEEKLY.git
cd GENAI-BIWEEKLY

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment variables (optional GEMINI_API_KEY)
cp .env.example .env

# 4. Run the assessment CLI (reloads persisted ./chroma_db automatically)
python3 main.py

# 5. Launch the Web UI
uvicorn server:app --host 127.0.0.1 --port 8000
# Open http://127.0.0.1:8000 (or http://127.0.0.1:8000/?autorun=1)
```
