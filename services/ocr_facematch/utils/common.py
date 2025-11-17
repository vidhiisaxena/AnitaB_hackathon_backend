"""
Shared utility helpers for the OCR + face matching microservice.
"""

from __future__ import annotations

import io
import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np
from fastapi import HTTPException, UploadFile


LOGGER_NAME = "ocr_facematch"


def get_logger() -> logging.Logger:
    """
    Configure and return a module-level logger.
    """
    logger = logging.getLogger(LOGGER_NAME)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def load_image_from_upload(upload: UploadFile) -> np.ndarray:
    """
    Convert an UploadFile into an OpenCV BGR image.
    """
    data = upload.file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    image_array = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=415, detail="Unreadable image format.")
    return image


def read_json(path: Path) -> Dict[str, Any]:
    """
    Read JSON file contents.
    """
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


@lru_cache
def project_root() -> Path:
    """
    Return the repository root path.
    """
    return Path(__file__).resolve().parents[3]


def models_dir() -> Path:
    """
    Path helper for models directory.
    """
    return project_root() / "services" / "ocr_facematch" / "models"


LOGGER = get_logger()

