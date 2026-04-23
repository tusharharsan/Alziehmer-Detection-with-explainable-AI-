"""
database/qdrant_wrapper.py
Local-disk Qdrant client wrapper for storing and searching
layer-wise GAP vectors with metadata.

DESIGN NOTE: Each layer can have a different vector dimension (channel count),
so we create one Qdrant collection per layer_name to avoid dimension conflicts.
Collections are named: {base_collection}_{layer_name}
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    Filter,
    FieldCondition,
    MatchValue,
    PointStruct,
    VectorParams,
)

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from alzheimer_rag.config import (
    QDRANT_COLLECTION_NAME,
    QDRANT_STORAGE_PATH,
)


class QdrantWrapper:
    """
    Thin wrapper around QdrantClient for this project.

    Each layer gets its own sub-collection because layers have different
    channel (vector) dimensions. Collections are named:
        {base_name}_{layer_name}   e.g. alzheimer_layers_layer_12
    """

    def __init__(
        self,
        collection_name: str = QDRANT_COLLECTION_NAME,
        storage_path: str = QDRANT_STORAGE_PATH,
    ) -> None:
        self._base_name = collection_name
        self._client = QdrantClient(path=storage_path)
        self._dims: Dict[str, int] = {}   # layer_name -> dim cache

    # ------------------------------------------------------------------
    def _collection_for(self, layer_name: str) -> str:
        """Return the Qdrant collection name for a given layer."""
        return f"{self._base_name}__{layer_name}"

    def _ensure_collection(self, layer_name: str, dim: int) -> None:
        """Create the per-layer collection if it doesn't exist yet."""
        col = self._collection_for(layer_name)
        existing = [c.name for c in self._client.get_collections().collections]
        if col not in existing:
            self._client.create_collection(
                collection_name=col,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )
        self._dims[layer_name] = dim

    # ------------------------------------------------------------------
    def upsert(self, vector: np.ndarray, metadata: Dict[str, Any]) -> str:
        """
        Insert (or update) a single vector with metadata.
        Requires metadata["layer_name"] to route to the correct collection.

        Returns the point_id used.
        """
        layer_name = metadata.get("layer_name", "default")
        dim = int(vector.shape[0])
        self._ensure_collection(layer_name, dim)
        col = self._collection_for(layer_name)

        point_id = str(uuid.uuid4())
        point = PointStruct(
            id=point_id,
            vector=vector.tolist(),
            payload=metadata,
        )
        self._client.upsert(collection_name=col, points=[point])
        return point_id

    # ------------------------------------------------------------------
    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 3,
        layer_name: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Return top_k most similar records.

        `layer_name` is required to identify which sub-collection to query.
        If the collection does not yet exist (no data), returns empty list.
        """
        if layer_name is None:
            raise ValueError("layer_name is required for QdrantWrapper.search()")

        dim = int(query_vector.shape[0])
        col = self._collection_for(layer_name)

        # If the collection doesn't exist, there's nothing to retrieve
        existing = [c.name for c in self._client.get_collections().collections]
        if col not in existing:
            return []

        results = self._client.query_points(
            collection_name=col,
            query=query_vector.tolist(),
            limit=top_k,
            with_payload=True,
        )

        points = results.points if hasattr(results, "points") else results
        return [
            {
                "score": r.score,
                "payload": r.payload,
            }
            for r in points
        ]

    # ------------------------------------------------------------------
    def count(self, layer_name: Optional[str] = None) -> int:
        """
        Return total number of stored points.
        If layer_name given, counts only that sub-collection.
        Otherwise sums across all sub-collections.
        """
        if layer_name:
            col = self._collection_for(layer_name)
            existing = [c.name for c in self._client.get_collections().collections]
            if col not in existing:
                return 0
            return self._client.count(collection_name=col).count

        existing = [c.name for c in self._client.get_collections().collections]
        total = 0
        for c in existing:
            if c.startswith(self._base_name):
                total += self._client.count(collection_name=c).count
        return total

    def delete_all_collections(self) -> None:
        """Drop all sub-collections (useful for tests)."""
        existing = [c.name for c in self._client.get_collections().collections]
        for c in existing:
            if c.startswith(self._base_name):
                self._client.delete_collection(c)

    # Keep backward-compatible alias for tests that use delete_collection()
    def delete_collection(self, layer_name: Optional[str] = None) -> None:
        if layer_name:
            col = self._collection_for(layer_name)
            self._client.delete_collection(col)
        else:
            self.delete_all_collections()
