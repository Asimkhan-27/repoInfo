"""Persistent Chroma vector storage with explicit embeddings."""

from pathlib import Path

from backend.indexing.models import CodeChunk, RetrievalResult


class VectorIndexError(Exception):
    pass


class ChromaVectorIndex:
    def __init__(self, upsert_batch_size: int = 256) -> None:
        self.upsert_batch_size = upsert_batch_size

    def write(
        self,
        chroma_path: Path,
        collection_name: str,
        chunks: list[CodeChunk],
        embeddings: list[list[float]],
    ) -> int:
        if len(chunks) != len(embeddings):
            raise VectorIndexError("Chunk and embedding counts differ.")
        for start in range(0, len(chunks), self.upsert_batch_size):
            self.write_batch(
                chroma_path,
                collection_name,
                chunks[start : start + self.upsert_batch_size],
                embeddings[start : start + self.upsert_batch_size],
            )
        count = self.count(chroma_path, collection_name)
        if count != len(chunks):
            raise VectorIndexError("Vector index count validation failed.")
        return count

    def write_batch(
        self,
        chroma_path: Path,
        collection_name: str,
        chunks: list[CodeChunk],
        embeddings: list[list[float]],
    ) -> None:
        if len(chunks) != len(embeddings):
            raise VectorIndexError("Chunk and embedding counts differ.")
        if not chunks:
            return
        try:
            import chromadb

            with chromadb.PersistentClient(path=str(chroma_path)) as client:
                collection = client.get_or_create_collection(
                    collection_name, metadata={"hnsw:space": "cosine"}
                )
                collection.upsert(
                    ids=[chunk.chunk_id for chunk in chunks],
                    documents=[chunk.text for chunk in chunks],
                    metadatas=[chunk.chroma_metadata() for chunk in chunks],
                    embeddings=embeddings,
                )
        except Exception as exc:
            raise VectorIndexError("Vector index write failed.") from exc

    def count(self, chroma_path: Path, collection_name: str) -> int:
        try:
            import chromadb

            with chromadb.PersistentClient(path=str(chroma_path)) as client:
                return client.get_collection(collection_name).count()
        except Exception as exc:
            raise VectorIndexError("Vector index count failed.") from exc

    def retrieve(
        self,
        chroma_path: Path,
        collection_name: str,
        query_embedding: list[float],
        k: int,
        fetch_k: int,
    ) -> list[RetrievalResult]:
        try:
            import chromadb

            with chromadb.PersistentClient(path=str(chroma_path)) as client:
                collection = client.get_collection(collection_name)
                count = collection.count()
                if count == 0:
                    return []
                result = collection.query(
                    query_embeddings=[query_embedding],
                    n_results=min(count, max(k, fetch_k)),
                    include=["documents", "metadatas", "distances"],
                )
                ids = (result.get("ids") or [[]])[0]
                documents = (result.get("documents") or [[]])[0]
                metadata = (result.get("metadatas") or [[]])[0]
                distances = (result.get("distances") or [[]])[0]
        except Exception as exc:
            raise VectorIndexError("Vector retrieval failed.") from exc
        return [
            RetrievalResult(
                chunk_id=chunk_id,
                text=document,
                relative_path=str(meta["relative_path"]),
                language=str(meta["language"]),
                start_line=int(meta["start_line"]),
                end_line=int(meta["end_line"]),
                symbol_name=str(meta["symbol_name"]) or None,
                symbol_kind=str(meta["symbol_kind"]) or None,
                parent_symbol=str(meta["parent_symbol"]) or None,
                distance=float(distance) if distance is not None else None,
            )
            for chunk_id, document, meta, distance in zip(
                ids[:k], documents[:k], metadata[:k], distances[:k], strict=True
            )
            if document is not None and meta is not None
        ]
