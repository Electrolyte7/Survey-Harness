from __future__ import annotations

from pathlib import Path

from src.harness.retrieval_index import EmbeddingCache, LocalRetrievalIndex


def test_local_retrieval_index_ranks_semantic_matches_first(tmp_path: Path) -> None:
    index = LocalRetrievalIndex(tmp_path)
    index.upsert("a", "This paper studies survey harness citation auditing and bibliography export.", {"kind": "paper"})
    index.upsert("b", "We discuss image generation for graphics and visual figures.", {"kind": "figure"})
    index.upsert("c", "A survey harness can use retrieval, citations, and memory for literature review.", {"kind": "survey"})

    results = index.search("citation audit for survey harness", top_k=2)

    assert results[0]["record_id"] in {"a", "c"}
    assert results[0]["score"] >= results[1]["score"]
    assert results[0]["metadata"]


def test_embedding_cache_records_hits_and_misses(tmp_path: Path) -> None:
    cache = EmbeddingCache(tmp_path / "cache.json")

    vector_1 = cache.get("retrieval memory and citations")
    vector_2 = cache.get("retrieval memory and citations")

    assert vector_1 == vector_2
    assert cache.misses == 1
    assert cache.hits == 1
