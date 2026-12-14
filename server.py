"""
FastAPI Web Server for the Mirai Academic & Hostel Handbook RAG System.
"""

from __future__ import annotations

from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from rag_engine import answer, answer_detailed, get_corpus_stats, get_or_build_vector_store

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="Mirai Handbook RAG Assistant",
    description="Strictly grounded RAG assistant for Mirai School of Technology Academic & Hostel Handbook",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

ASSESSMENT_QUESTIONS = [
    {
        "id": "Q1",
        "label": "Attendance (72%)",
        "question": "I have 72% attendance this semester. How many attendance marks will I receive, and am I eligible to appear for the final examination?",
    },
    {
        "id": "Q2",
        "label": "Medical Leave Deadline",
        "question": "Within how many days after recovery must a student submit supporting documents for Medical Leave? What happens if the documents are submitted after this period?",
    },
    {
        "id": "Q3",
        "label": "Swimming Pool & Squash Fee",
        "question": "What is the monthly subscription fee for using the campus swimming pool and indoor squash court?",
    },
    {
        "id": "Q4",
        "label": "New Student Club",
        "question": "What minimum percentage of batch-student support is required to propose a new student club, and which authority reviews the proposal first?",
    },
    {
        "id": "Q5",
        "label": "Campus Wi-Fi Password",
        "question": "What is the default WPA2 password for the Mirai_Student_5G campus Wi-Fi network?",
    },
]


class QueryRequest(BaseModel):
    question: str


@app.on_event("startup")
def startup_event() -> None:
    """Ensure persisted ChromaDB vector store is loaded on startup."""
    get_or_build_vector_store(rebuild=False)


@app.get("/")
def serve_home() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/stats")
def api_stats() -> dict:
    return get_corpus_stats()


@app.get("/api/assessment")
def api_assessment() -> list[dict]:
    return ASSESSMENT_QUESTIONS


@app.post("/api/ask")
def api_ask(payload: QueryRequest) -> dict:
    return answer_detailed(payload.question)


@app.post("/api/rebuild")
def api_rebuild() -> dict:
    get_or_build_vector_store(rebuild=True)
    return {"status": "rebuilt", "stats": get_corpus_stats()}


if __name__ == "__main__":
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=False)
