from typing import Any

import torch
from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer


class HybridRetriever:
    def __init__(
        self,
        embed_model: str = "BAAI/bge-small-en-v1.5",
        rerank_model: str = "BAAI/bge-reranker-base",
        collection_name: str = "ops_kb",
    ):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.encoder = SentenceTransformer(embed_model, device=device)
        self.reranker = CrossEncoder(rerank_model, device=device)
        self.qdrant = QdrantClient(":memory:")
        self.collection_name = collection_name
        self.documents: list[str] = []
        self.bm25: BM25Okapi | None = None

    def index_documents(self, docs: list[str]) -> None:
        self.documents = docs
        tokenized = [doc.lower().split() for doc in docs]
        self.bm25 = BM25Okapi(tokenized)

        vectors = self.encoder.encode(docs, normalize_embeddings=True)
        dim = vectors.shape[1]

        self.qdrant.recreate_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
        )
        points = [
            models.PointStruct(id=idx, vector=vec.tolist(), payload={"text": doc})
            for idx, (doc, vec) in enumerate(zip(docs, vectors))
        ]
        self.qdrant.upsert(collection_name=self.collection_name, points=points)

    def retrieve(self, query: str, top_k: int = 3, candidate_pool: int = 8) -> list[dict[str, Any]]:
        if not self.documents or self.bm25 is None:
            return []

        # 1. Dense Search
        q_vec = self.encoder.encode([query], normalize_embeddings=True)[0].tolist()
        dense_hits = self.qdrant.query_points(
            collection_name=self.collection_name, query=q_vec, limit=candidate_pool
        ).points
        dense_ranks = {hit.id: rank for rank, hit in enumerate(dense_hits)}

        # 2. Sparse BM25 Search
        bm25_scores = self.bm25.get_scores(query.lower().split())
        sparse_ids = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:candidate_pool]
        sparse_ranks = {doc_id: rank for rank, doc_id in enumerate(sparse_ids)}

        # 3. Reciprocal Rank Fusion (RRF)
        rrf_scores: dict[int, float] = {}
        for doc_id in set(dense_ranks) | set(sparse_ranks):
            score = 0.0
            if doc_id in dense_ranks:
                score += 1.0 / (60 + dense_ranks[doc_id])
            if doc_id in sparse_ranks:
                score += 1.0 / (60 + sparse_ranks[doc_id])
            rrf_scores[doc_id] = score

        fused_ids = sorted(rrf_scores, key=lambda i: rrf_scores[i], reverse=True)[:candidate_pool]
        candidates = [self.documents[i] for i in fused_ids]

        # 4. Cross-Encoder Reranking (accelerated on Colab T4 GPU)
        pairs = [[query, doc] for doc in candidates]
        rerank_scores = self.reranker.predict(pairs)
        ranked = sorted(zip(candidates, rerank_scores), key=lambda x: x[1], reverse=True)[:top_k]

        return [{"text": doc, "rerank_score": float(score)} for doc, score in ranked]
