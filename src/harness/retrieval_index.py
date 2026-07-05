from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class EmbeddingRecord:
    record_id: str
    text: str
    vector: list[float]
    metadata: dict[str, Any]
    content_hash: str
    model_id: str


class EmbeddingCache:
    def __init__(self, cache_path: Path, dimension: int = 256, model_id: str = "hash-tfidf-v1") -> None:
        self.cache_path = cache_path
        self.dimension = dimension
        self.model_id = model_id
        self._cache: dict[str, list[float]] = {}
        self.hits = 0
        self.misses = 0
        self._load()

    def get(self, text: str) -> list[float]:
        key = self._cache_key(text)
        if key in self._cache:
            self.hits += 1
            return list(self._cache[key])
        self.misses += 1
        vector = _vectorize(text, dimension=self.dimension)
        self._cache[key] = list(vector)
        self._save()
        return vector

    def _cache_key(self, text: str) -> str:
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        return f"{self.model_id}:{self.dimension}:{digest}"

    def _load(self) -> None:
        if not self.cache_path.exists():
            return
        try:
            payload = json.loads(self.cache_path.read_text(encoding="utf-8"))
        except Exception:
            return
        if isinstance(payload, dict):
            self._cache = {key: [float(v) for v in value] for key, value in payload.get("cache", {}).items() if isinstance(value, list)}

    def _save(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"cache": self._cache, "model_id": self.model_id, "dimension": self.dimension}
        self.cache_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


class LocalRetrievalIndex:
    def __init__(self, root: Path, dimension: int = 256, model_id: str = "hash-tfidf-v1") -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.dimension = dimension
        self.model_id = model_id
        self.index_path = self.root / "semantic_index.json"
        self.cache = EmbeddingCache(self.root / "embedding_cache.json", dimension=dimension, model_id=model_id)
        self._records: list[EmbeddingRecord] = []
        self._load()

    def upsert(self, record_id: str, text: str, metadata: dict[str, Any] | None = None) -> EmbeddingRecord:
        vector = self.cache.get(text)
        content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        record = EmbeddingRecord(
            record_id=record_id,
            text=text,
            vector=vector,
            metadata=dict(metadata or {}),
            content_hash=content_hash,
            model_id=self.model_id,
        )
        self._records = [item for item in self._records if item.record_id != record_id]
        self._records.append(record)
        self._save()
        return record

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        query_vector = self.cache.get(query)
        scored = [
            {
                "record_id": record.record_id,
                "score": _cosine_similarity(query_vector, record.vector),
                "text": record.text,
                "metadata": record.metadata,
                "content_hash": record.content_hash,
                "model_id": record.model_id,
            }
            for record in self._records
        ]
        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[:top_k]

    def as_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "dimension": self.dimension,
            "records": [
                {
                    "record_id": record.record_id,
                    "text": record.text,
                    "vector": record.vector,
                    "metadata": record.metadata,
                    "content_hash": record.content_hash,
                    "model_id": record.model_id,
                }
                for record in self._records
            ],
            "cache": {
                "hits": self.cache.hits,
                "misses": self.cache.misses,
            },
        }

    def _load(self) -> None:
        if not self.index_path.exists():
            return
        try:
            payload = json.loads(self.index_path.read_text(encoding="utf-8"))
        except Exception:
            return
        records = payload.get("records", []) if isinstance(payload, dict) else []
        loaded: list[EmbeddingRecord] = []
        for item in records:
            if not isinstance(item, dict):
                continue
            loaded.append(
                EmbeddingRecord(
                    record_id=str(item.get("record_id", "")),
                    text=str(item.get("text", "")),
                    vector=[float(value) for value in item.get("vector", []) if isinstance(value, (int, float))],
                    metadata=dict(item.get("metadata", {})) if isinstance(item.get("metadata", {}), dict) else {},
                    content_hash=str(item.get("content_hash", "")),
                    model_id=str(item.get("model_id", self.model_id)),
                )
            )
        self._records = loaded

    def _save(self) -> None:
        payload = self.as_dict()
        self.index_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _vectorize(text: str, *, dimension: int) -> list[float]:
    values = [0.0] * dimension
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if not tokens:
        return values
    for token in tokens:
        if len(token) < 2:
            continue
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "big") % dimension
        weight = 1.0 + min(len(token), 12) / 12.0
        values[bucket] += weight
    norm = math.sqrt(sum(value * value for value in values)) or 1.0
    return [value / norm for value in values]


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        size = min(len(left), len(right))
        left = left[:size]
        right = right[:size]
    return sum(a * b for a, b in zip(left, right))
