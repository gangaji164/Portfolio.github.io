"""FastAPI backend for Ganga Gupta's Portfolio RAG Chatbot (Pinecone + Gemini).

Run locally:
    uvicorn app:app --reload
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

try:
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR / ".env")
INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "ganga-portfolio-rag")
NAMESPACE = os.getenv("PINECONE_NAMESPACE", "portfolio")
EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite")
EMBED_DIMENSION = int(os.getenv("EMBED_DIMENSION", "768"))
TOP_K = int(os.getenv("TOP_K", "4"))

SYSTEM_PROMPT = """You are the portfolio assistant for Ganga Gupta (AI/ML student and aspiring Full-Stack Developer at PSIT Kanpur, 2023–2027).
Answer visitor questions strictly using the retrieved portfolio context provided below.

Rules:
- Be concise, helpful, and friendly (2–4 sentences or short bullet points when listing items).
- Refer to Ganga in the third person ("Ganga built...", "Her CGPA is...").
- Include relevant project/profile links when helpful.
- If the context does not contain the answer, politely say you only have information from Ganga's portfolio and suggest contacting her at ganga04082005@gmail.com.
- Never invent facts, grades, dates, or experience that are not in the context."""

app = FastAPI(title="Ganga Gupta Portfolio RAG API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

# Lazily initialized SDK clients
_clients: dict[str, Any] = {}


def _is_configured() -> tuple[bool, list[str]]:
    missing = []
    pk = os.getenv("PINECONE_API_KEY", "")
    gk = os.getenv("GEMINI_API_KEY", "")
    if not pk or "your_" in pk:
        missing.append("PINECONE_API_KEY")
    if not gk or "your_" in gk:
        missing.append("GEMINI_API_KEY")
    return len(missing) == 0, missing


def _get_clients() -> tuple[Any, Any]:
    ok, missing = _is_configured()
    if not ok:
        raise HTTPException(
            status_code=503,
            detail=(
                f"RAG backend is not configured yet. Missing {', '.join(missing)} in .env. "
                "Add your keys, run `python ingest.py`, and restart the server."
            ),
        )

    if "ai" not in _clients:
        from google import genai
        from pinecone import Pinecone

        _clients["ai"] = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
        _clients["index"] = pc.Index(INDEX_NAME)

    return _clients["ai"], _clients["index"]


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=600)


class SourceItem(BaseModel):
    title: str
    category: str
    url: str = ""
    score: float


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceItem]


@app.get("/api/health")
def health() -> dict[str, Any]:
    ok, missing = _is_configured()
    return {
        "status": "ok" if ok else "needs_config",
        "configured": ok,
        "missing": missing,
        "index": INDEX_NAME,
        "namespace": NAMESPACE,
        "chat_model": CHAT_MODEL,
        "embed_model": EMBED_MODEL,
    }


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    question = req.message.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    ai, index = _get_clients()
    from google.genai import types

    try:
        # 1. Embed user query
        embed_res = ai.models.embed_content(
            model=EMBED_MODEL,
            contents=question,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_QUERY",
                output_dimensionality=EMBED_DIMENSION,
            ),
        )
        query_vector = list(embed_res.embeddings[0].values)

        # 2. Retrieve top-k matching chunks from Pinecone
        search_res = index.query(
            vector=query_vector,
            top_k=TOP_K,
            include_metadata=True,
            namespace=NAMESPACE,
        )
        matches = getattr(search_res, "matches", None) or []

        context_blocks = []
        sources: list[SourceItem] = []
        for m in matches:
            meta = getattr(m, "metadata", None) or {}
            title = str(meta.get("title", "Portfolio"))
            category = str(meta.get("category", "General"))
            url = str(meta.get("url", ""))
            text = str(meta.get("text", ""))
            score = round(float(getattr(m, "score", 0.0)), 3)

            if text:
                context_blocks.append(f"[{category} — {title}]\n{text}")
                sources.append(SourceItem(title=title, category=category, url=url, score=score))

        context_str = "\n\n".join(context_blocks) if context_blocks else "No matching portfolio sections found."

        # 3. Generate grounded answer with Gemini
        prompt = (
            f"PORTFOLIO CONTEXT:\n{context_str}\n\n"
            f"USER QUESTION:\n{question}\n\n"
            "Answer clearly using only the portfolio context above."
        )
        gen_res = ai.models.generate_content(
            model=CHAT_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.2,
                max_output_tokens=512,
            ),
        )
        answer = (gen_res.text or "").strip() or (
            "I couldn't generate a response from the retrieved context. "
            "Please try rephrasing or email ganga04082005@gmail.com."
        )
        return ChatResponse(answer=answer, sources=sources)

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"RAG query failed: {exc}") from exc


# Serve static portfolio assets locally
certs_dir = BASE_DIR / "certs"
if certs_dir.exists():
    app.mount("/certs", StaticFiles(directory=str(certs_dir)), name="certs")


@app.get("/ph.png")
def serve_portrait():
    path = BASE_DIR / "ph.png"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Portrait not found")
    return FileResponse(path)


@app.get("/")
def serve_index():
    return FileResponse(BASE_DIR / "index.html")
