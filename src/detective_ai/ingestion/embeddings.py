"""Shared embedding utilities using sentence-transformers (CPU).

Provides text and image embedding generation for evidence indexing.
"""

from __future__ import annotations

import logging
import time

import numpy as np

from detective_ai.config import settings
from detective_ai.storage.cache import cache

logger = logging.getLogger(__name__)

# Lazy-loaded model singleton
_text_model = None
# When embeddings turned out to be unusable: not tried again before this
# (time.monotonic()), so that one missing package or one unreachable model
# download does not slow down every piece of evidence after it.
_retry_at = 0.0
_RETRY_SECONDS = 300.0


def _get_text_model():
    """Lazy-load the sentence-transformer model."""
    global _text_model
    if _text_model is None:
        from sentence_transformers import SentenceTransformer

        logger.info(f"Loading embedding model: {settings.embedding_model}")
        _text_model = SentenceTransformer(settings.embedding_model, device="cpu")
        logger.info("Embedding model loaded.")
    return _text_model


def embed_text(text: str, use_cache: bool = True) -> list[float]:
    """Generate a text embedding using sentence-transformers.

    Args:
        text: Input text to embed.
        use_cache: Whether to cache the result.

    Returns:
        List of floats (384-dim for all-MiniLM-L6-v2).
    """
    if use_cache:
        cache_key = f"emb:text:{hash(text)}"
        cached = cache.get(cache_key)
        if cached is not None:
            return cached

    model = _get_text_model()
    embedding = model.encode(text, normalize_embeddings=True)
    result = embedding.tolist()

    if use_cache:
        cache.set(cache_key, result, ttl=7200)

    return result


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Batch embed multiple texts.

    Args:
        texts: List of input texts.

    Returns:
        List of embedding vectors.
    """
    if not texts:
        return []

    model = _get_text_model()
    embeddings = model.encode(texts, normalize_embeddings=True, batch_size=32)
    return [e.tolist() for e in embeddings]


def compute_cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    a_arr = np.array(a)
    b_arr = np.array(b)
    dot = np.dot(a_arr, b_arr)
    norm = np.linalg.norm(a_arr) * np.linalg.norm(b_arr)
    if norm == 0:
        return 0.0
    return float(dot / norm)


def try_embed_texts(texts: list[str]) -> list[list[float]] | None:
    """`embed_texts`, or None when no embedding model can be used.

    Embeddings are an optional extra (`pip install "detective-ai[embeddings]"`).
    Without them evidence is stored all the same, and is found by its
    words, its times and the people in it instead of by meaning.
    """
    global _retry_at
    if not texts:
        return []
    if time.monotonic() < _retry_at:
        return None
    try:
        return embed_texts(texts)
    except ImportError:
        _retry_at = float("inf")  # not installed: that will not change while running
        logger.warning(
            "sentence-transformers is not installed: evidence is stored without "
            "embeddings and matched by words and times. Install "
            "\"detective-ai[embeddings]\" for matching by meaning."
        )
    except Exception as e:
        _retry_at = time.monotonic() + _RETRY_SECONDS
        logger.warning(f"Text embeddings are unavailable for now ({e}).")
    return None


def try_embed_text(text: str) -> list[float] | None:
    """`embed_text`, or None when no embedding model can be used."""
    vectors = try_embed_texts([text])
    return vectors[0] if vectors else None
