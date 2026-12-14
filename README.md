# Mirai Academic & Hostel Handbook — Strictly Grounded RAG System

A Retrieval-Augmented Generation (RAG) system built for the **Mirai School of Technology Academic & Hostel Policy Handbook** (50-page official PDF). It answers student queries on attendance policies, medical leave, campus facilities, student clubs, and hostel rules strictly from retrieved PDF evidence, returning exact page/chunk citations or `[not found]` when information is absent from the handbook.

---

## 1. RAG Architecture & Workflow

```mermaid
flowchart LR
    PDF["Handbook PDF (50 pages)"] --> Ingest["PyMuPDF Ingestion"]
    Ingest --> Chunk["RecursiveCharacterTextSplitter (1200 chars / 200 overlap)"]
    Chunk --> Embed["SentenceTransformer (all-MiniLM-L6-v2)"]
    Embed --> Chroma["Persisted ChromaDB (./chroma_db, 144 chunks)"]
    Query["Student Query"] --> Hybrid["Hybrid Retrieval (Cosine + BM25)"]
    Chroma --> Hybrid
    Hybrid --> Gate{"Strict Grounding Gate"}
    Gate -- "Evidence Missing" --> NotFound["Return [not found]"]
    Gate -- "Grounded" --> Synth["Grounded Synthesis (Gemini API or Local Extractive)"]
    Synth --> Out["{answer, sources}"]
```

---

## 2. Technical Implementation

- **PDF Ingestion (`rag_engine.py`)**: Loads `data/mirai_academic_and_hostel_handbook_50p.pdf` page-by-page using `pymupdf`, preserving exact page numbers (`1`–`50`).
- **Text Chunking**: Splits each page using `RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=200)` into **144** overlapping chunks with metadata (`page`, `chunk_id`, `source`).
- **Embedding Generation**: Encodes chunks with `sentence-transformers/all-MiniLM-L6-v2` (normalized 384-d embeddings).
- **Vector Database & Persistence**: Stores embeddings and documents in `chromadb.PersistentClient(path="./chroma_db")` (`mirai_handbook` collection, cosine space). Subsequent runs reload the persisted database immediately without re-embedding.
- **Hybrid Retrieval & Strict Grounding**: Combines ChromaDB cosine similarity (`0.65`) with BM25 lexical scoring (`0.35`), followed by a grounding gate (`is_query_grounded`) that verifies both semantic relevance and key entity/term presence. If unsupported, it returns `{"answer": "[not found]", "sources": []}`.
- **Environment Variables**: All paths, model names, and optional API keys (`GEMINI_API_KEY`) are loaded from `.env` via `python-dotenv` (see `.env.example`).
- **Required Function**:
  ```python
  from rag_engine import answer
  result = answer("...")  # -> {"answer": <str>, "sources": [<page_or_chunk_id>, ...]}
  ```

---

## 3. Assessment Questions & Generated Answers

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

## 4. Expected vs. Actual Generated Answers

| Question | Expected Answer | Actual Generated Answer | Source Reference | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Q1** | 4 marks (`60%–74.99%` tier); strictly debarred / not eligible (below 75% threshold unless medical exemption up to 15%) | 4 marks (`60%–74.99%`); strictly DEBARRED (not eligible) unless condoned via approved medical exemption buffer (up to 15%) | `Page 7 (p7_c2)` | Match |
| **Q2** | Within 7 days of recovery to Campus Manager; late requests not accepted and treated as unauthorized absence | Within 7 days of recovery to Campus Manager; late requests NOT accepted, treated as regular unauthorized absence with zero relaxation | `Page 24 (p24_c2)` | Match |
| **Q3** | `[not found]` (swimming pool & squash court not in handbook) | `[not found]` | `[]` | Match |
| **Q4** | At least 40% of total batch students; reviewed first by the designated Faculty Coordinator | At least 40% of total batch students; submitted to designated Faculty Coordinator for initial review and feasibility approval | `Page 38 (p38_c2)` | Match |
| **Q5** | `[not found]` (Wi-Fi / WPA2 password not in handbook) | `[not found]` | `[]` | Match |

---

## 5. Execution Output Screenshot

![Project Execution Output](assets/execution_output.png)

---

## 6. Setup & Running Locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure environment variables
cp .env.example .env

# 3. Run the assessment CLI
python3 main.py

# 4. Launch the interactive Web UI
uvicorn server:app --host 127.0.0.1 --port 8000
# Open http://127.0.0.1:8000
```
