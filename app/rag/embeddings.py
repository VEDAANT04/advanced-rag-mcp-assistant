"""Local sentence-transformer embeddings."""

from sentence_transformers import SentenceTransformer

from app.rag.config import DEFAULT_MODEL


def create_embedder(model_name: str = DEFAULT_MODEL) -> SentenceTransformer:
    """Load a model on CPU; first use downloads weights into the model cache."""
    try:
        return SentenceTransformer(model_name, device="cpu")
    except (OSError, RuntimeError) as exc:
        raise RuntimeError("Could not load embedding model. Check cache or download access.") from exc


def embed_texts(model: SentenceTransformer, texts: list[str]) -> list[list[float]]:
    """Return normalized vectors computed locally, without an embedding API key."""
    if not texts:
        return []
    return model.encode(
        texts, normalize_embeddings=True, convert_to_numpy=True,
        show_progress_bar=False,
    ).tolist()
