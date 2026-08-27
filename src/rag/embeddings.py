"""
embeddings.py — Embeddings using ChromaDB's built-in ONNX model.

ChromaDB ships with its own default embedding function based on
all-MiniLM-L6-v2 via ONNX runtime — NO torch, NO API key needed!
It downloads a small ~23MB ONNX model on first use (cached after that).

This avoids the 2GB+ PyTorch download while still providing
high-quality semantic embeddings for RAG.
"""

import logging
from functools import lru_cache
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_embedding_function():
    """
    Get ChromaDB's built-in ONNX embedding function.

    Uses all-MiniLM-L6-v2 via ONNX runtime.
    - First call: downloads ~23MB model (fast, one-time)
    - Subsequent calls: instant (cached by lru_cache)
    - No API key, no PyTorch, no GPU needed

    Returns:
        ChromaDB-compatible embedding function.
    """
    logger.info("Loading ONNX embedding model (all-MiniLM-L6-v2)...")
    ef = ONNXMiniLM_L6_V2()
    logger.info("ONNX embedding model ready.")
    return ef


def get_embeddings():
    """
    Alias for compatibility — returns the ONNX embedding function.
    Used by vectorstore.py.
    """
    return get_embedding_function()
