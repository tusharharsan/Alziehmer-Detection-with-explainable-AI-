"""
database/retriever.py
High-level RAG retrieval helper that queries the Qdrant wrapper
and formats results for the LLM summarizer.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from alzheimer_rag.database.qdrant_wrapper import QdrantWrapper
from alzheimer_rag.config import TOP_K_RETRIEVAL


def retrieve_similar(
    query_vectors: Dict[str, np.ndarray],
    db: QdrantWrapper,
    top_k: int = TOP_K_RETRIEVAL,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    For each layer vector in `query_vectors`, retrieve the top-K
    most similar historical records from Qdrant.

    Parameters
    ----------
    query_vectors : dict[layer_name -> np.ndarray]
    db : QdrantWrapper
    top_k : int

    Returns
    -------
    dict[layer_name -> list of {score, payload}]
    """
    results: Dict[str, List[Dict[str, Any]]] = {}
    for layer_name, vector in query_vectors.items():
        hits = db.search(query_vector=vector, top_k=top_k, layer_name=layer_name)
        results[layer_name] = hits
    return results


def format_retrieval_context(
    retrieval: Dict[str, List[Dict[str, Any]]]
) -> str:
    """
    Convert retrieval results into a human-readable string block
    suitable for inclusion in an LLM prompt.
    """
    lines: List[str] = ["=== Historical RAG Context ==="]
    for layer_name, hits in retrieval.items():
        lines.append(f"\n[{layer_name}]")
        if not hits:
            lines.append("  No similar historical records found.")
            continue
        for rank, h in enumerate(hits, 1):
            p = h["payload"]
            lines.append(
                f"  #{rank} | similarity={h['score']:.3f} | "
                f"patient={p.get('patient_id','?')} | "
                f"diagnosis={p.get('diagnosis','?')} | "
                f"heatmap={p.get('heatmap_path','?')}"
            )
    return "\n".join(lines)
