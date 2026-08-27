"""
vectorstore.py — ChromaDB vector store for document RAG.

Uses ChromaDB's native client with its built-in ONNX embedding function.
No PyTorch or sentence-transformers needed — just ONNX runtime (bundled with chromadb).

Handles:
  - Creating/loading ChromaDB collection
  - Ingesting uploaded PDF documents (chunked)
  - Semantic similarity search for RAG
"""

import logging
import os
import io
from typing import List, Optional, Tuple

import pdfplumber
import chromadb
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

from src.utils.config import config

logger = logging.getLogger(__name__)

# Collection name in ChromaDB
COLLECTION_NAME = "research_documents"

# Text splitting settings
CHUNK_SIZE = 800         # Characters per chunk
CHUNK_OVERLAP = 150      # Overlap to preserve context at boundaries


# ─────────────────────────────────────────────────────────────────────────────
# ChromaDB Client + Collection
# ─────────────────────────────────────────────────────────────────────────────

def get_chroma_client(persist: bool = True) -> chromadb.ClientAPI:
    """
    Get a ChromaDB client.

    Args:
        persist: If True, use persistent storage on disk.
                 If False (e.g., Render free tier), use in-memory.
    """
    if persist:
        os.makedirs(config.chroma_persist_dir, exist_ok=True)
        return chromadb.PersistentClient(path=config.chroma_persist_dir)
    else:
        return chromadb.EphemeralClient()


def get_collection(client: chromadb.ClientAPI) -> chromadb.Collection:
    """
    Get or create the ChromaDB collection with ONNX embeddings.
    """
    ef = ONNXMiniLM_L6_V2()
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},  # Use cosine similarity
    )
    return collection


def get_vectorstore(persist: bool = True):
    """
    Get a ready-to-use (client, collection) tuple.

    Returns:
        Tuple of (ChromaDB client, collection)
    """
    client = get_chroma_client(persist=persist)
    collection = get_collection(client)
    return client, collection


# ─────────────────────────────────────────────────────────────────────────────
# PDF Ingestion
# ─────────────────────────────────────────────────────────────────────────────

def _split_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Split text into overlapping chunks."""
    if not text.strip():
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk.strip())
        start += chunk_size - overlap
    return chunks


def extract_text_from_document(file_bytes: bytes, filename: str) -> List[dict]:
    """
    Extract text from a document (PDF, DOCX, XLSX, PPTX, TXT, MD, CSV) and split into chunks.
    """
    try:
        ext = filename.lower().split('.')[-1]
        full_text = ""
        
        if ext == 'pdf':
            with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
                for page_num, page in enumerate(pdf.pages, start=1):
                    page_text = page.extract_text()
                    if page_text:
                        full_text += f"\n[Page {page_num}]\n{page_text}\n"
                        
        elif ext in ['docx', 'doc']:
            import docx
            doc = docx.Document(io.BytesIO(file_bytes))
            full_text = "\n".join([para.text for para in doc.paragraphs])
            
        elif ext == 'xlsx':
            import pandas as pd
            # Read all sheets
            xls = pd.ExcelFile(io.BytesIO(file_bytes))
            for sheet_name in xls.sheet_names:
                df = pd.read_excel(xls, sheet_name=sheet_name)
                full_text += f"\n[Sheet: {sheet_name}]\n{df.to_string()}\n"
                
        elif ext == 'pptx':
            from pptx import Presentation
            prs = Presentation(io.BytesIO(file_bytes))
            for i, slide in enumerate(prs.slides, 1):
                slide_text = []
                for shape in slide.shapes:
                    if hasattr(shape, "text"):
                        slide_text.append(shape.text)
                if slide_text:
                    full_text += f"\n[Slide {i}]\n{' '.join(slide_text)}\n"
                    
        elif ext in ['txt', 'md', 'csv']:
            full_text = file_bytes.decode('utf-8', errors='ignore')
            
        else:
            logger.warning(f"Unsupported file extension for {filename}")
            return []

        if not full_text.strip():
            logger.warning(f"No text extracted from {filename}")
            return []

        chunks = _split_text(full_text)
        records = []
        for i, chunk in enumerate(chunks):
            records.append({
                "id": f"{filename}__chunk_{i}",
                "document": chunk,
                "metadata": {
                    "source": filename,
                    "type": f"uploaded_{ext}",
                    "chunk_index": i,
                },
            })

        logger.info(f"Extracted {len(records)} chunks from {filename}")
        return records

    except Exception as e:
        logger.error(f"Error extracting document {filename}: {e}")
        raise ValueError(f"Could not read document '{filename}': {str(e)}")


def add_documents_to_collection(
    files: List[Tuple[bytes, str]],
    collection: chromadb.Collection,
) -> int:
    """
    Add uploaded documents to the ChromaDB collection.
    """
    all_records = []
    for file_bytes, filename in files:
        records = extract_text_from_document(file_bytes, filename)
        all_records.extend(records)

    if not all_records:
        return 0

    # Add in batches of 100 (ChromaDB limit per call)
    batch_size = 100
    for i in range(0, len(all_records), batch_size):
        batch = all_records[i:i + batch_size]
        # Skip if IDs already exist (re-upload protection)
        existing = collection.get(ids=[r["id"] for r in batch])
        new_records = [r for r in batch if r["id"] not in existing["ids"]]
        if new_records:
            collection.add(
                ids=[r["id"] for r in new_records],
                documents=[r["document"] for r in new_records],
                metadatas=[r["metadata"] for r in new_records],
            )

    logger.info(f"Added {len(all_records)} chunks to ChromaDB collection")
    return len(all_records)


# ─────────────────────────────────────────────────────────────────────────────
# Semantic Search
# ─────────────────────────────────────────────────────────────────────────────

def search_documents(
    query: str,
    collection: chromadb.Collection,
    k: int = 5,
) -> List[dict]:
    """
    Search for relevant document chunks using semantic similarity.

    Args:
        query      : The user's research question
        collection : ChromaDB collection to search
        k          : Number of results to return

    Returns:
        List of result dicts with 'document', 'metadata', 'distance'
    """
    try:
        count = collection.count()
        if count == 0:
            return []

        n_results = min(k, count)
        results = collection.query(
            query_texts=[query],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        hits = []
        if results and results["documents"]:
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                # Filter by distance threshold (lower = more similar)
                if dist < 1.2:  # cosine distance < 1.2 = relevant enough
                    hits.append({
                        "document": doc,
                        "metadata": meta,
                        "distance": dist,
                    })

        logger.info(f"Found {len(hits)} relevant chunks for query: {query[:60]}...")
        return hits

    except Exception as e:
        logger.error(f"Search error: {e}")
        return []


def get_document_count(collection: chromadb.Collection) -> int:
    """Return the number of chunks stored in the collection."""
    try:
        return collection.count()
    except Exception:
        return 0
