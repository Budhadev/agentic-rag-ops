import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer


@dataclass
class CacheEntry:
    query: str
    embedding: np.ndarray
    response: dict[str, Any]
    timestamp: float = field(default_factory=time.time)


class SemanticCache:
    def __init__(
        self,
        encoder: SentenceTransformer,
        similarity_threshold: float = 0.90,
        ttl_seconds: int = 3600,
    ):
        self.encoder = encoder
        self.threshold = similarity_threshold
        self.ttl = ttl_seconds
        self.entries: list[CacheEntry] = []
        self.stats = {"hits": 0, "misses": 0, "hit_latencies_ms": [], "miss_latencies_ms": []}

    def lookup(self, query: str) -> dict[str, Any] | None:
        start = time.perf_counter()
        if not self.entries:
            self.stats["misses"] += 1
            return None

        q_vec = self.encoder.encode([query], normalize_embeddings=True)[0]
        now = time.time()
        best_score = -1.0
        best_entry: CacheEntry | None = None

        for entry in self.entries:
            if now - entry.timestamp > self.ttl:
                continue
            score = float(np.dot(q_vec, entry.embedding))
            if score > best_score:
                best_score = score
                best_entry = entry

        elapsed_ms = (time.perf_counter() - start) * 1000
        if best_entry is not None and best_score >= self.threshold:
            self.stats["hits"] += 1
            self.stats["hit_latencies_ms"].append(round(elapsed_ms, 2))
            return {
                **best_entry.response,
                "cache_hit": True,
                "similarity": round(best_score, 4),
                "lookup_ms": round(elapsed_ms, 2),
            }

        self.stats["misses"] += 1
        return None

    def store(self, query: str, response: dict[str, Any], cold_latency_ms: float = 0.0) -> None:
        q_vec = self.encoder.encode([query], normalize_embeddings=True)[0]
        self.entries.append(CacheEntry(query=query, embedding=q_vec, response=response))
        if cold_latency_ms > 0:
            self.stats["miss_latencies_ms"].append(round(cold_latency_ms, 2))

    def telemetry_summary(self) -> dict[str, Any]:
        hits = self.stats["hits"]
        misses = self.stats["misses"]
        total = hits + misses
        avg_hit = np.mean(self.stats["hit_latencies_ms"]) if self.stats["hit_latencies_ms"] else 0.0
        avg_miss = (
            np.mean(self.stats["miss_latencies_ms"]) if self.stats["miss_latencies_ms"] else 0.0
        )
        return {
            "total_queries": total,
            "hit_rate": round(hits / total, 3) if total else 0.0,
            "avg_cached_ms": round(float(avg_hit), 2),
            "avg_cold_ms": round(float(avg_miss), 2),
        }
