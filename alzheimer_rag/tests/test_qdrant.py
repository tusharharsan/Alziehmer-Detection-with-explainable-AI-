"""
tests/test_qdrant.py
Unit test: Qdrant insert and search work correctly with dummy vectors.
Uses a throwaway in-memory style via a temp directory.
"""

import sys
import tempfile
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from alzheimer_rag.database.qdrant_wrapper import QdrantWrapper


def _make_wrapper(tmp_path: Path) -> QdrantWrapper:
    return QdrantWrapper(
        collection_name="test_collection",
        storage_path=str(tmp_path / "qdrant_test"),
    )


def test_upsert_and_count(tmp_path):
    db = _make_wrapper(tmp_path)
    vec = np.random.randn(256).astype(np.float32)
    vec /= np.linalg.norm(vec)
    pid = db.upsert(vec, {"layer_name": "l0", "patient_id": "p1", "diagnosis": "Unknown", "heatmap_path": "n/a"})
    assert isinstance(pid, str) and len(pid) > 0
    assert db.count() >= 1


def test_search_returns_results(tmp_path):
    db = _make_wrapper(tmp_path)
    dim = 128
    # Insert 5 random vectors
    for i in range(5):
        v = np.random.randn(dim).astype(np.float32)
        v /= np.linalg.norm(v)
        db.upsert(v, {"layer_name": "l0", "patient_id": f"p{i}", "diagnosis": "Unknown", "heatmap_path": f"/p{i}.png"})

    query = np.random.randn(dim).astype(np.float32)
    query /= np.linalg.norm(query)
    results = db.search(query, top_k=3, layer_name="l0")
    assert len(results) <= 3
    for r in results:
        assert "score" in r
        assert "payload" in r
        assert r["payload"]["layer_name"] == "l0"


def test_layer_filter(tmp_path):
    db = _make_wrapper(tmp_path)
    dim = 64
    for layer in ["l0", "l1"]:
        for i in range(3):
            v = np.random.randn(dim).astype(np.float32)
            v /= np.linalg.norm(v)
            db.upsert(v, {"layer_name": layer, "patient_id": f"{layer}_p{i}",
                          "diagnosis": "Unknown", "heatmap_path": "/x.png"})

    query = np.random.randn(dim).astype(np.float32)
    query /= np.linalg.norm(query)
    results = db.search(query, top_k=5, layer_name="l0")
    for r in results:
        assert r["payload"]["layer_name"] == "l0", "Filter should only return l0 entries"
