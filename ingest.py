"""Ingest portfolio knowledge chunks into Pinecone using Gemini embeddings.

Usage:
    python ingest.py           # creates index if missing and upserts all chunks
    python ingest.py --dry-run # validates data/portfolio.json without API calls
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv

try:
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass

load_dotenv(Path(__file__).parent / ".env")

DATA_PATH = Path(__file__).parent / "data" / "portfolio.json"
INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "ganga-portfolio-rag")
CLOUD = os.getenv("PINECONE_CLOUD", "aws")
REGION = os.getenv("PINECONE_REGION", "us-east-1")
NAMESPACE = os.getenv("PINECONE_NAMESPACE", "portfolio")
EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
EMBED_DIMENSION = int(os.getenv("EMBED_DIMENSION", "768"))


def load_chunks(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Knowledge base file not found: {path}")
    chunks = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(chunks, list) or not chunks:
        raise ValueError("portfolio.json must be a non-empty JSON array.")
    required = {"id", "category", "title", "text"}
    for i, item in enumerate(chunks):
        missing = required - set(item.keys())
        if missing:
            raise ValueError(f"Chunk #{i} is missing keys: {sorted(missing)}")
    return chunks


def ensure_index(pc) -> object:
    from pinecone import ServerlessSpec

    existing = {idx.name for idx in pc.list_indexes()}
    if INDEX_NAME not in existing:
        print(f"Creating Pinecone serverless index '{INDEX_NAME}' ({CLOUD}/{REGION}, dim={EMBED_DIMENSION})...")
        pc.create_index(
            name=INDEX_NAME,
            dimension=EMBED_DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(cloud=CLOUD, region=REGION),
        )
        # Wait until index is ready
        for _ in range(30):
            desc = pc.describe_index(INDEX_NAME)
            status = getattr(desc, "status", None)
            if status and getattr(status, "ready", False):
                break
            time.sleep(2)
        print("Index is ready.")
    else:
        print(f"Using existing Pinecone index '{INDEX_NAME}'.")
    return pc.Index(INDEX_NAME)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest portfolio data into Pinecone.")
    parser.add_argument("--dry-run", action="store_true", help="Validate portfolio.json without calling APIs.")
    args = parser.parse_args()

    chunks = load_chunks(DATA_PATH)
    print(f"Loaded {len(chunks)} portfolio chunks from {DATA_PATH.name}.")

    if args.dry_run:
        categories = sorted({c["category"] for c in chunks})
        print(f"Dry run OK. Categories: {', '.join(categories)}")
        return

    pinecone_key = os.getenv("PINECONE_API_KEY")
    gemini_key = os.getenv("GEMINI_API_KEY")
    if not pinecone_key or "your_" in pinecone_key:
        raise SystemExit("Error: Set a valid PINECONE_API_KEY in .env before running ingest.py")
    if not gemini_key or "your_" in gemini_key:
        raise SystemExit("Error: Set a valid GEMINI_API_KEY in .env before running ingest.py")

    from google import genai
    from google.genai import types
    from pinecone import Pinecone

    ai = genai.Client(api_key=gemini_key)
    pc = Pinecone(api_key=pinecone_key)
    index = ensure_index(pc)

    vectors = []
    for chunk in chunks:
        embed_input = f"{chunk['category']} — {chunk['title']}\n{chunk['text']}"
        res = ai.models.embed_content(
            model=EMBED_MODEL,
            contents=embed_input,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_DOCUMENT",
                output_dimensionality=EMBED_DIMENSION,
            ),
        )
        values = list(res.embeddings[0].values)
        vectors.append(
            {
                "id": chunk["id"],
                "values": values,
                "metadata": {
                    "category": chunk["category"],
                    "title": chunk["title"],
                    "url": chunk.get("url", ""),
                    "text": chunk["text"],
                },
            }
        )
        print(f"  Embedded [{chunk['category']}] {chunk['title']}")

    index.upsert(vectors=vectors, namespace=NAMESPACE)
    print(f"\nSuccessfully upserted {len(vectors)} vectors to '{INDEX_NAME}' (namespace='{NAMESPACE}').")


if __name__ == "__main__":
    main()
