"""
config.py — Central configuration for the RAG-Augmented DenseNet201 system.
Edit GOOGLE_API_KEY or set it as an environment variable before running.
"""

import os
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent.parent          # alzheimer_rag/../  (project root)
OUTPUT_DIR = BASE_DIR / "alzheimer_rag" / "outputs" / "heatmaps"
QDRANT_STORAGE_PATH = str(BASE_DIR / "qdrant_storage")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Model ──────────────────────────────────────────────────────────────────────
# DenseNet201 has 201 layers total (features block).
# We hook at these indices within model.features children (0-indexed).
HOOK_LAYER_INDICES = [12, 25, 38, 51]   # spread across early→deep (safer than 50/100/150/200)
HOOK_LAYER_NAMES   = ["layer_12", "layer_25", "layer_38", "layer_51"]

# ImageNet normalisation stats
IMG_MEAN = [0.485, 0.456, 0.406]
IMG_STD  = [0.229, 0.224, 0.225]
INPUT_SIZE = 224   # DenseNet expects 224×224

# ── Qdrant ─────────────────────────────────────────────────────────────────────
QDRANT_COLLECTION_NAME = "alzheimer_layers"
QDRANT_VECTOR_DIM = 1920   # DenseNet201 final block channels; actual dim set dynamically

# ── LLM ───────────────────────────────────────────────────────────────────────
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "AIzaSyDISZ61jGrlzhdB4O88cuFI6a2LubOCVcE")   # from user
GEMINI_MODEL   = "gemini-2.0-flash"

# ── Inference ─────────────────────────────────────────────────────────────────
TOP_K_RETRIEVAL = 3          # how many similar historical records to pull from Qdrant
HEATMAP_ALPHA   = 0.5        # blend weight for heatmap overlay (0=original, 1=heatmap)
