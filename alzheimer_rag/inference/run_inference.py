"""
inference/run_inference.py
End-to-end orchestrator: loads image -> forward pass -> pipelines -> Qdrant -> Grad-CAM -> LLM.

Usage (CLI):
    python -m alzheimer_rag.inference.run_inference \
        --image path/to/mri.jpg \
        --patient_id patient_001
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from alzheimer_rag.config import (
    HEATMAP_ALPHA,
    HOOK_LAYER_INDICES,
    HOOK_LAYER_NAMES,
    IMG_MEAN,
    IMG_STD,
    INPUT_SIZE,
    OUTPUT_DIR,
    TOP_K_RETRIEVAL,
)
from alzheimer_rag.database.qdrant_wrapper import QdrantWrapper
from alzheimer_rag.database.retriever import format_retrieval_context, retrieve_similar
from alzheimer_rag.explainability.gradcam import GradCAM
from alzheimer_rag.model.densenet_model import load_densenet201
from alzheimer_rag.model.hook_manager import HookManager
from alzheimer_rag.model.ood_detector import OODRejectionError, validate_mri_or_raise
from alzheimer_rag.pipelines.heatmap_pipeline import tensor_to_heatmap
from alzheimer_rag.pipelines.vector_pipeline import tensor_to_vector
from alzheimer_rag.rag.summarizer import generate_summary

# ── Preprocessing ─────────────────────────────────────────────────────────────
_preprocess = transforms.Compose(
    [
        transforms.ToPILImage(),
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMG_MEAN, std=IMG_STD),
    ]
)


def load_mri_image(image_path: str) -> tuple[torch.Tensor, np.ndarray]:
    """
    Load an MRI image file and return:
      - input_tensor : (1, 3, 224, 224) float32 normalised
      - original_bgr : (H, W, 3) uint8 for heatmap overlay
    """
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    # Convert to RGB for torchvision
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    tensor = _preprocess(img_rgb).unsqueeze(0)   # (1, 3, 224, 224)
    return tensor, img_bgr


def run_inference(image_path: str, patient_id: str, relaxed_ood: bool = False) -> Dict[str, Any]:
    """
    Full pipeline inference.

    Args:
        image_path:   Path to the input image.
        patient_id:   Session/patient identifier.
        relaxed_ood:  If True, OOD check issues a warning instead of raising
                      (useful for synthetic test images). Set False in production.

    Returns a structured result dict containing:
        diagnosis, confidence, heatmap_paths, gradcam_path,
        rag_retrieval, llm_summary
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Inference] Device: {device}")
    print(f"[Inference] Loading image: {image_path}")

    # ── 0. OOD Gate — reject non-MRI images before any DB writes ──────
    try:
        validate_mri_or_raise(image_path, relaxed=relaxed_ood)
    except OODRejectionError as e:
        raise

    # ── 1. Load & preprocess image ────────────────────────────────────
    input_tensor, original_bgr = load_mri_image(image_path)
    input_tensor = input_tensor.to(device)

    # ── 2. Load model + attach hooks ──────────────────────────────────
    print("[Inference] Loading DenseNet201 (pretrained ImageNet weights)...")
    model, all_layers = load_densenet201(device)
    manager = HookManager(all_layers, HOOK_LAYER_INDICES, HOOK_LAYER_NAMES)
    manager.clear()

    # ── 3. Forward pass (eval, no grad needed for hooks) ──────────────
    print("[Inference] Running forward pass...")
    with torch.no_grad():
        output = model(input_tensor)

    captures = manager.get_captures()
    manager.remove()
    print(f"[Inference] Captured {len(captures)} layer tensors: {list(captures.keys())}")

    # ── 4. Pipeline A + B for each captured layer ──────────────────────
    db = QdrantWrapper()
    heatmap_paths: Dict[str, str] = {}
    query_vectors: Dict[str, np.ndarray] = {}

    # ── Map prediction to ImageNet class (General Object Detection for now) ──
    from torchvision.models import DenseNet201_Weights
    probs = torch.softmax(output, dim=1)
    pred_class = int(output.argmax(dim=1).item())
    confidence_raw = float(probs[0, pred_class].item())

    # Dynamically fetch the real 1000 categories from the weights
    weights = DenseNet201_Weights.IMAGENET1K_V1
    categories = weights.meta["categories"]
    diagnosis_label = categories[pred_class].title()  # e.g. "Golden Retriever"

    print(f"[Inference] Preliminary diagnosis: {diagnosis_label} ({confidence_raw:.1%})")
    print("[Inference] Generating layer heatmaps and vectors...")

    for layer_name, tensor in captures.items():
        # Pipeline A — heatmap
        hmap_path = tensor_to_heatmap(
            tensor=tensor,
            original_mri_np=original_bgr,
            layer_name=layer_name,
            patient_id=patient_id,
            output_dir=OUTPUT_DIR,
            alpha=HEATMAP_ALPHA,
        )
        heatmap_paths[layer_name] = str(hmap_path)
        print(f"  [Heatmap] {layer_name} -> {hmap_path.name}")

        # Pipeline B — vector
        vec_data = tensor_to_vector(
            tensor=tensor,
            layer_name=layer_name,
            patient_id=patient_id,
            diagnosis=diagnosis_label,
            heatmap_path=str(hmap_path),
        )
        query_vectors[layer_name] = vec_data["vector"]

        # Upsert to Qdrant
        db.upsert(vec_data["vector"], vec_data["metadata"])
        print(f"  [Qdrant]  Vector ({vec_data['dimension']}d) upserted for {layer_name}")

    # ── 5. Grad-CAM on final layer ────────────────────────────────────
    print("[Inference] Computing Grad-CAM...")
    gradcam = GradCAM(model=model)
    gradcam_path, cam_confidence, cam_class = gradcam.generate(
        input_tensor=input_tensor,
        original_mri_np=original_bgr,
        patient_id=patient_id,
        output_dir=OUTPUT_DIR,
        class_idx=pred_class,
        alpha=HEATMAP_ALPHA,
    )
    print(f"  [GradCAM] Saved -> {gradcam_path.name}")

    # ── 6. RAG retrieval ──────────────────────────────────────────────
    print("[Inference] Querying Qdrant for similar historical records...")
    retrieval = retrieve_similar(query_vectors, db, top_k=TOP_K_RETRIEVAL)
    rag_context = format_retrieval_context(retrieval)

    # ── 7. LLM summarize ──────────────────────────────────────────────
    print("[Inference] Generating LLM diagnostic summary...")
    summary = generate_summary(
        patient_id=patient_id,
        raw_diagnosis_label=diagnosis_label,
        confidence=confidence_raw,
        heatmap_paths=heatmap_paths,
        gradcam_path=str(gradcam_path),
        rag_context=rag_context,
    )

    result = {
        "patient_id": patient_id,
        "diagnosis": diagnosis_label,
        "confidence": round(confidence_raw, 4),
        "heatmap_paths": heatmap_paths,
        "gradcam_path": str(gradcam_path),
        "rag_retrieval": retrieval,
        "llm_summary": summary,
    }

    print("\n" + "=" * 60)
    print("INFERENCE COMPLETE")
    print("=" * 60)
    print(f"Diagnosis : {diagnosis_label}  ({confidence_raw:.1%})")
    print(f"Heatmaps  : {list(heatmap_paths.values())}")
    print(f"Grad-CAM  : {gradcam_path}")
    print("\n-- LLM Summary --")
    safe_summary = summary.encode("ascii", errors="replace").decode("ascii")
    print(safe_summary)

    return result


# ── CLI entry point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Alzheimer's RAG Inference")
    parser.add_argument("--image",       required=True, help="Path to MRI image (PNG/JPG)")
    parser.add_argument("--patient_id",  required=True, help="Patient identifier string")
    parser.add_argument("--relaxed-ood", action="store_true",
                        help="Bypass OOD check (for non-MRI test images)")
    args = parser.parse_args()
    run_inference(args.image, args.patient_id, relaxed_ood=args.relaxed_ood)
