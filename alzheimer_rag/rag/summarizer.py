"""
rag/summarizer.py
Three-agent agentic LLM workflow for diagnostic summarisation.

AGENT ARCHITECTURE:
  Agent 1 — The Radiologist (Visual Analyst)
    Input:  Heatmap images + Grad-CAM image (multimodal)
    Output: Pure visual description of where the model's attention clustered
            across the 4 intercepted layers. No diagnosis. Only observations.

  Agent 2 — The Data Analyst (RAG Context Reader)
    Input:  Qdrant retrieval context (text only)
    Output: Summary of the historical precedents: similarity scores, past
            diagnoses, and how this case compares to the database.

  Agent 3 — The Chief Medical Officer (CMO / Synthesiser)
    Input:  Agent 1 output + Agent 2 output + metadata (text only)
    Output: Final comprehensive diagnostic report, synthesising visual
            evidence with historical context.

WHY THREE AGENTS:
  A single monolithic prompt asking Gemini to simultaneously look at images,
  read database records, AND write a report causes hallucination and shallow
  analysis. Sequential specialised agents each focus on ONE job, producing
  verifiable intermediate outputs before handing off to the next.

Fallback: If no API key is set, generates a structured offline ASCII report.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Optional

from alzheimer_rag.config import GEMINI_MODEL, GOOGLE_API_KEY


# ── Offline fallback ──────────────────────────────────────────────────────────
def _offline_report(
    patient_id: str,
    raw_diagnosis_label: str,
    confidence: float,
    heatmap_paths: Dict[str, str],
    gradcam_path: str,
    rag_context: str,
) -> str:
    heatmap_info = "\n".join(f"  * {name}: {path}" for name, path in heatmap_paths.items())
    return f"""
==================================================================
      AI DIAGNOSTIC PIPELINE - OFFLINE REPORT
==================================================================

Session ID   : {patient_id}
Prediction   : {raw_diagnosis_label}
Confidence   : {confidence:.1%}

Layer Heatmaps (SPP bicubic+guided):
{heatmap_info}

Grad-CAM (Final Layer): {gradcam_path}

{rag_context}

Note: Set GOOGLE_API_KEY for a full 3-agent AI diagnostic narrative.
  $env:GOOGLE_API_KEY = "your_key"  (PowerShell)
"""


# ── Gemini helper ─────────────────────────────────────────────────────────────
def _call_gemini(client, prompt: str, images: list = None) -> str:
    """Call Gemini with optional images. Returns response text."""
    from google import genai
    contents = [prompt] + (images or [])
    response = client.models.generate_content(model=GEMINI_MODEL, contents=contents)
    return response.text


# ── Agent 1: Radiologist ──────────────────────────────────────────────────────
def _agent1_radiologist(
    client,
    raw_diagnosis_label: str,
    heatmap_paths: Dict[str, str],
    gradcam_path: str,
) -> str:
    """
    AGENT 1 – The Visual Radiologist.
    Looks ONLY at the heatmap images and Grad-CAM. Produces a pure visual
    description of where activations are clustering layer by layer.
    """
    from PIL import Image

    prompt = f"""You are Agent 1 — The Visual Radiologist.
You are analysing internal activation heatmaps from a DenseNet201 deep learning model.
The model predicted: **{raw_diagnosis_label}**

You have been provided with {len(heatmap_paths)} intermediate layer heatmaps and 1 Grad-CAM image.
The heatmaps are laid over the original input image. Red/yellow = high activation (model is focused here).
Blue/green = low activation (model is ignoring this region).

Your ONLY task: Provide a purely visual, layer-by-layer description. Do NOT guess the diagnosis.
Describe exactly:
  1. Which spatial regions light up in each layer heatmap (early vs deep layers).
  2. How the focus shifts as the network gets deeper.
  3. In the final Grad-CAM image, which exact physical features drove the final prediction.

Layer order: {list(heatmap_paths.keys())} then the Grad-CAM.
Be precise. Reference specific locations (top-left, centre, edges, etc.)."""

    images = []
    for p in heatmap_paths.values():
        if os.path.exists(p):
            images.append(Image.open(p))
    if os.path.exists(gradcam_path):
        images.append(Image.open(gradcam_path))

    return _call_gemini(client, prompt, images)


# ── Agent 2: Data Analyst ─────────────────────────────────────────────────────
def _agent2_data_analyst(
    client,
    raw_diagnosis_label: str,
    confidence: float,
    rag_context: str,
) -> str:
    """
    AGENT 2 – The Data Analyst.
    Reads ONLY the Qdrant RAG retrieval text. No images.
    Summarises similarity scores and historical precedent.
    """
    prompt = f"""You are Agent 2 — The Historical Data Analyst.
You are analysing the results of a vector similarity search in a medical AI database.
The current model prediction is: **{raw_diagnosis_label}** (confidence: {confidence:.1%})

Below is the retrieved historical context from the Qdrant vector database.
These are the most mathematically similar feature fingerprints from past sessions,
retrieved using Cosine Similarity on Spatial Pyramid Pooling vectors.

=== RAG Retrieval Context ===
{rag_context}

Your ONLY task:
  1. Report the similarity scores and what they mean statistically.
  2. Describe what the historical cases had in common with the current input.
  3. Note any contradictions (e.g., high similarity but different historical diagnosis).
  4. Estimate the reliability of the historical evidence.

Do NOT look at images. Text analysis only."""

    return _call_gemini(client, prompt)


# ── Agent 3: CMO / Synthesiser ────────────────────────────────────────────────
def _agent3_cmo(
    client,
    patient_id: str,
    raw_diagnosis_label: str,
    confidence: float,
    radiologist_report: str,
    analyst_report: str,
) -> str:
    """
    AGENT 3 – The Chief Medical Officer.
    Takes Agent 1 and Agent 2 outputs and synthesises a final report.
    No raw images or database context — only the two agent reports.
    """
    prompt = f"""You are Agent 3 — The Chief Medical Officer (CMO).
You are the final decision-maker in a multi-agent AI diagnostic pipeline.
You have received structured reports from two specialist agents.

=== Model Metadata ===
Session ID   : {patient_id}
Prediction   : {raw_diagnosis_label}
Confidence   : {confidence:.1%}

=== From Agent 1 (The Visual Radiologist) ===
{radiologist_report}

=== From Agent 2 (The Data Analyst) ===
{analyst_report}

Your task — write the FINAL comprehensive diagnostic report with the following structure:

## 1. Executive Summary
State the prediction, confidence, and a one-paragraph high-level conclusion.

## 2. Visual Evidence Synthesis
Summarise what the radiologist found in the heatmaps. Explain what the layer-by-layer
shift in attention means in terms of how the network built up its reasoning.

## 3. Historical Context & Database Confidence
Synthesise the analyst's findings. Does the database support or contradict the prediction?

## 4. Reasoning Chain
Explain step-by-step how the model went from raw input features to its final prediction,
citing the visual and statistical evidence provided to you.

## 5. Confidence Assessment & Caveats
Discuss the reliability of this AI output. What are the limitations?
What should a human expert verify before acting on this prediction?

Be authoritative, structured, and scientifically rigorous."""

    return _call_gemini(client, prompt)


# ── Public entry point ────────────────────────────────────────────────────────
def generate_summary(
    patient_id: str,
    raw_diagnosis_label: str,
    confidence: float,
    heatmap_paths: Dict[str, str],
    gradcam_path: str,
    rag_context: str,
) -> str:
    """
    Run the 3-agent agentic workflow and return the final CMO report.
    Falls back to offline report if no API key is set or any agent fails.
    """
    api_key = GOOGLE_API_KEY or os.environ.get("GOOGLE_API_KEY", "")

    if not api_key:
        return _offline_report(
            patient_id, raw_diagnosis_label, confidence,
            heatmap_paths, gradcam_path, rag_context
        )

    try:
        from google import genai
        client = genai.Client(api_key=api_key)

        print("[Agent 1/3] Radiologist analysing heatmaps visually...")
        agent1_out = _agent1_radiologist(client, raw_diagnosis_label, heatmap_paths, gradcam_path)

        print("[Agent 2/3] Data Analyst reading RAG context...")
        agent2_out = _agent2_data_analyst(client, raw_diagnosis_label, confidence, rag_context)

        print("[Agent 3/3] CMO synthesising final report...")
        final_report = _agent3_cmo(
            client, patient_id, raw_diagnosis_label, confidence,
            agent1_out, agent2_out
        )

        # Include intermediate agent outputs for full transparency
        full_output = (
            "\n" + "=" * 60 + "\n"
            "AGENT 1 — RADIOLOGIST VISUAL REPORT\n"
            + "=" * 60 + "\n"
            + agent1_out + "\n\n"
            + "=" * 60 + "\n"
            "AGENT 2 — DATA ANALYST HISTORICAL REPORT\n"
            + "=" * 60 + "\n"
            + agent2_out + "\n\n"
            + "=" * 60 + "\n"
            "AGENT 3 — CMO FINAL DIAGNOSTIC REPORT\n"
            + "=" * 60 + "\n"
            + final_report
        )
        return full_output

    except Exception as exc:
        return (
            f"[Agentic workflow error: {exc}]\n\n"
            + _offline_report(
                patient_id, raw_diagnosis_label, confidence,
                heatmap_paths, gradcam_path, rag_context
            )
        )


# Keep for backward compatibility with test_inference.py
DIAGNOSIS_LABELS = {
    0: "Cognitively Normal",
    1: "Alzheimer's Disease",
}
