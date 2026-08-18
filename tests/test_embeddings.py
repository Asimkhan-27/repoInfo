import pytest

from backend.indexing.embeddings import EmbeddingError, EmbeddingService


class FakeModel:
    def __init__(self) -> None:
        self.calls = []

    def encode(self, texts, **kwargs):
        self.calls.append((list(texts), kwargs))
        return [[float(index), 1.0] for index, _ in enumerate(texts)]


def test_document_and_query_embedding_prefix_behavior() -> None:
    service = EmbeddingService("fake-model", "cpu", 2)
    model = FakeModel()
    service._model = model

    documents = service.embed_documents(["document one", "document two"])
    query = service.embed_query("authentication")

    assert model.calls[0][0] == ["document one", "document two"]
    assert model.calls[1][0] == [service.QUERY_PREFIX + "authentication"]
    assert model.calls[0][1]["normalize_embeddings"] is True
    assert documents == [[0.0, 1.0], [1.0, 1.0]]
    assert query == [0.0, 1.0]


def test_non_finite_embedding_is_rejected() -> None:
    service = EmbeddingService("fake-model", "cpu", 2)
    model = FakeModel()
    model.encode = lambda texts, **kwargs: [[float("nan"), 1.0] for _ in texts]
    service._model = model

    with pytest.raises(EmbeddingError, match="non-finite"):
        service.embed_documents(["document"])
