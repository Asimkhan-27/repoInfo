"""Lazy process-reused sentence-transformers embedding service."""

import math
from threading import Lock


class EmbeddingError(Exception):
    pass


class EmbeddingService:
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, model_name: str, device: str, batch_size: int) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._model = None
        self._lock = Lock()
        self.dimension: int | None = None

    def _get_model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    try:
                        from sentence_transformers import SentenceTransformer

                        self._model = SentenceTransformer(self.model_name, device=self.device)
                    except Exception as exc:
                        raise EmbeddingError("Embedding model could not be loaded.") from exc
        return self._model

    def embed_documents(self, documents: list[str]) -> list[list[float]]:
        return self._encode(documents)

    def embed_query(self, query: str) -> list[float]:
        vectors = self._encode([self.QUERY_PREFIX + query])
        return vectors[0]

    def _encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            encoded = self._get_model().encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            vectors = [[float(value) for value in row] for row in encoded]
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError("Embedding generation failed.") from exc
        if len(vectors) != len(texts) or not vectors or not vectors[0]:
            raise EmbeddingError("Embedding output shape was invalid.")
        dimension = len(vectors[0])
        if any(len(vector) != dimension for vector in vectors):
            raise EmbeddingError("Embedding dimensions were inconsistent.")
        if any(not math.isfinite(value) for vector in vectors for value in vector):
            raise EmbeddingError("Embedding output contained non-finite values.")
        self.dimension = dimension
        return vectors
