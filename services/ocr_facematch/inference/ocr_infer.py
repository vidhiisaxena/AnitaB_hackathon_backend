"""
ONNX Runtime based OCR pipeline with Tesseract fallback.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import onnxruntime as ort
import pytesseract

from services.ocr_facematch.preprocessing.deskew import deskew
from services.ocr_facematch.preprocessing.denoise import denoise_bilateral, denoise_gaussian
from services.ocr_facematch.utils.common import LOGGER, models_dir, read_json


class OCRInference:
    """
    Wraps OCR preprocessing, ONNX inference, decoding, and fallback logic.
    """

    def __init__(
        self,
        model_filename: str = "ocr_model.onnx",
        label_map_filename: str = "label_map.json",
        image_height: int = 32,
    ) -> None:
        self.image_height = image_height
        model_path = models_dir() / model_filename
        label_map_path = models_dir() / label_map_filename
        self.label_map = self._load_label_map(label_map_path)
        self.session = self._create_session(model_path)
        LOGGER.info("OCR model loaded from %s", model_path)

    @staticmethod
    def _create_session(model_path: Path) -> ort.InferenceSession:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        return ort.InferenceSession(model_path.as_posix(), providers=providers)

    @staticmethod
    def _load_label_map(path: Path) -> Dict[int, str]:
        data = read_json(path)
        return {int(k): str(v) for k, v in data.items()}

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        image = deskew(image)
        image = denoise_gaussian(image)
        image = denoise_bilateral(image)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        new_w = int((self.image_height / h) * w)
        resized = cv2.resize(gray, (new_w, self.image_height))
        normalized = resized.astype(np.float32) / 255.0
        normalized = np.expand_dims(normalized, axis=0)  # (1, H, W)
        normalized = np.expand_dims(normalized, axis=0)  # (1, 1, H, W)
        return normalized

    def decode(self, logits: np.ndarray) -> str:
        """
        Greedy decode from logits to text string.
        """
        sequence = np.argmax(logits, axis=-1)[0]  # (seq_len,)
        prev_index = None
        chars: List[str] = []
        for index in sequence:
            if index == prev_index:
                continue
            prev_index = index
            if int(index) == 0:
                continue
            char = self.label_map.get(int(index), "")
            chars.append(char)
        return "".join(chars).strip()

    def infer(self, image: np.ndarray) -> str:
        """
        Perform OCR with ONNX and fallback to Tesseract on failure.
        """
        processed = self.preprocess(image)
        input_name = self.session.get_inputs()[0].name
        try:
            outputs = self.session.run(None, {input_name: processed})
            text = self.decode(outputs[0])
            LOGGER.info("OCR inference succeeded.")
            if text:
                return text
        except Exception as exc:
            LOGGER.warning("ONNX OCR inference failed: %s", exc, exc_info=True)
        LOGGER.info("Falling back to Tesseract OCR.")
        return pytesseract.image_to_string(image)

