"""
FastAPI application exposing OCR and face matching endpoints.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, List
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from services.ocr_facematch.inference.face_embed import FaceEmbeddingService
from services.ocr_facematch.inference.match import FaceMatcher
from services.ocr_facematch.inference.ocr_infer import OCRInference
from services.ocr_facematch.utils.common import LOGGER, load_image_from_upload

app = FastAPI(
    title="ocr_facematch",
    description="Document OCR and face matching microservice.",
    version="1.0.0",
)


class FaceMatchResponse(BaseModel):
    similarity: float
    is_match: bool


@lru_cache
def get_ocr_service() -> OCRInference:
    return OCRInference()


@lru_cache
def get_face_service() -> FaceEmbeddingService:
    return FaceEmbeddingService()


@lru_cache
def get_matcher() -> FaceMatcher:
    return FaceMatcher(threshold=0.65)


@app.post("/ocr")
async def extract_text(image: UploadFile = File(...)) -> Dict[str, Any]:
    """
    Run OCR pipeline on the given document image.
    """
    LOGGER.info("Received OCR request for filename=%s", image.filename)
    cv_image = load_image_from_upload(image)
    text = get_ocr_service().infer(cv_image)
    return {"text": text.strip()}


@app.post("/face/embedding")
async def face_embedding(image: UploadFile = File(...)) -> Dict[str, List[float]]:
    """
    Generate face embeddings for downstream matching.
    """
    LOGGER.info("Received face embedding request filename=%s", image.filename)
    cv_image = load_image_from_upload(image)
    try:
        embedding = get_face_service().extract_embedding(cv_image)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"embedding": embedding.tolist()}


@app.post("/face/match", response_model=FaceMatchResponse)
async def face_match(
    reference_image: UploadFile = File(...),
    probe_image: UploadFile = File(...),
) -> FaceMatchResponse:
    """
    Compare two faces and return similarity + match decision.
    """
    LOGGER.info(
        "Received face match request reference=%s probe=%s",
        reference_image.filename,
        probe_image.filename,
    )
    ref_img = load_image_from_upload(reference_image)
    probe_img = load_image_from_upload(probe_image)
    service = get_face_service()
    try:
        ref_embedding = service.extract_embedding(ref_img)
        probe_embedding = service.extract_embedding(probe_img)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    result = get_matcher().compare(ref_embedding, probe_embedding)
    return FaceMatchResponse(**result)


@app.get("/liveness")
async def liveness_stub() -> JSONResponse:
    """
    Stubbed liveness endpoint for future enhancements.
    """
    LOGGER.info("Liveness check hit.")
    return JSONResponse({"status": "ok", "message": "Liveness detection not implemented yet."})


@app.get("/health")
async def healthcheck() -> Dict[str, str]:
    """
    Basic health endpoint for readiness probes.
    """
    return {"status": "healthy"}

