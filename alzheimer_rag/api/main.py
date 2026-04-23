"""
api/main.py
FastAPI application exposing POST /predict for the Alzheimer's RAG pipeline.
"""

from __future__ import annotations

import io
import sys
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

PROJECT_ROOT = Path(__file__).parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from alzheimer_rag.inference.run_inference import run_inference

app = FastAPI(
    title="Alzheimer's RAG Detection API",
    description=(
        "Layer-wise RAG-augmented DenseNet201 for Alzheimer's Disease detection. "
        "Upload a brain MRI image and receive a diagnosis, heatmaps, and an "
        "LLM-generated layer-by-layer diagnostic narrative."
    ),
    version="1.0.0",
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict(
    image: UploadFile = File(..., description="Brain MRI image (PNG, JPG, etc.)"),
    patient_id: str = Form(default="unknown_patient", description="Patient identifier"),
):
    """
    Run the full inference pipeline on an uploaded MRI image.

    Returns JSON with:
    - patient_id
    - diagnosis (str)
    - confidence (float)
    - heatmap_paths (dict[layer_name -> local path])
    - gradcam_path (str)
    - rag_retrieval (dict)
    - llm_summary (str)
    """
    # Validate file type
    if image.content_type not in ("image/jpeg", "image/png", "image/bmp", "image/tiff"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {image.content_type}. Use PNG or JPEG.",
        )

    # Save upload to a temp file so cv2 can read it
    suffix = Path(image.filename or "upload.jpg").suffix or ".jpg"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await image.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        result = run_inference(image_path=tmp_path, patient_id=patient_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    # rag_retrieval contains numpy arrays via metadata — convert to plain dicts
    # The retrieval dict has lists of {score: float, payload: dict} which are all serialisable
    return JSONResponse(content=result)
