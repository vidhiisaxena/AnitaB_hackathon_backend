"""
Face detection and embedding extraction pipeline.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import onnxruntime as ort

from services.ocr_facematch.utils.common import LOGGER, models_dir

BoundingBox = Tuple[int, int, int, int]


class FaceDetector:
    """
    Simple face detector that prefers ONNX Runtime models and falls back to Haar cascades.
    """

    def __init__(self, model_filename: Optional[str] = None, confidence_threshold: float = 0.6) -> None:
        self.confidence_threshold = confidence_threshold
        self.session: Optional[ort.InferenceSession] = None
        self.input_name: Optional[str] = None
        if model_filename:
            model_path = models_dir() / model_filename
            if model_path.exists():
                self.session = ort.InferenceSession(
                    model_path.as_posix(),
                    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                )
                self.input_name = self.session.get_inputs()[0].name
                LOGGER.info("Face detector ONNX model loaded from %s", model_path)
        self.haar_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

    def detect(self, image: np.ndarray) -> List[BoundingBox]:
        if self.session:
            try:
                return self._detect_with_onnx(image)
            except Exception as exc:
                LOGGER.warning("ONNX face detection failed: %s. Falling back to Haar cascade.", exc)
        return self._detect_with_haar(image)

    def _detect_with_onnx(self, image: np.ndarray) -> List[BoundingBox]:
        resized = cv2.resize(image, (320, 320))
        blob = resized[:, :, ::-1].astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))
        blob = np.expand_dims(blob, axis=0)
        outputs = self.session.run(None, {self.input_name: blob})
        h, w = image.shape[:2]
        boxes: List[BoundingBox] = []
        for output in outputs:
            tensor = np.squeeze(output)
            if tensor.ndim == 1:
                tensor = np.expand_dims(tensor, axis=0)
            for detection in tensor:
                if detection.shape[-1] < 5:
                    continue
                score = detection[-1]
                if score < self.confidence_threshold:
                    continue
                x_center, y_center, width, height = detection[:4]
                x_center *= w
                y_center *= h
                width *= w
                height *= h
                x1 = max(int(x_center - width / 2), 0)
                y1 = max(int(y_center - height / 2), 0)
                x2 = min(int(x_center + width / 2), w - 1)
                y2 = min(int(y_center + height / 2), h - 1)
                boxes.append((x1, y1, x2 - x1, y2 - y1))
        if boxes:
            return boxes
        return self._detect_with_haar(image)

    def _detect_with_haar(self, image: np.ndarray) -> List[BoundingBox]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        detections = self.haar_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
        return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in detections]


class FaceEmbeddingService:
    """
    Encapsulates detection + embedding extraction using ONNX Runtime.
    """

    def __init__(
        self,
        embedding_model_filename: str = "face_model.onnx",
        detector_model_filename: Optional[str] = None,
    ) -> None:
        self.embedding_session = ort.InferenceSession(
            (models_dir() / embedding_model_filename).as_posix(),
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        self.embedding_input = self.embedding_session.get_inputs()[0].name
        self.detector = FaceDetector(detector_model_filename)
        LOGGER.info("Face embedding model loaded.")

    def _preprocess_face(self, face_image: np.ndarray, size: int = 112) -> np.ndarray:
        resized = cv2.resize(face_image, (size, size))
        normalized = resized[:, :, ::-1].astype(np.float32) / 255.0
        normalized = (normalized - 0.5) / 0.5  # normalize to [-1, 1]
        tensor = np.transpose(normalized, (2, 0, 1))
        tensor = np.expand_dims(tensor, axis=0)
        return tensor

    def extract_embedding(self, image: np.ndarray) -> np.ndarray:
        boxes = self.detector.detect(image)
        if not boxes:
            raise ValueError("No face detected.")
        x, y, w, h = boxes[0]
        face_crop = image[y : y + h, x : x + w]
        if face_crop.size == 0:
            raise ValueError("Failed to crop detected face.")
        tensor = self._preprocess_face(face_crop)
        embedding = self.embedding_session.run(None, {self.embedding_input: tensor})[0]
        embedding = np.squeeze(embedding)
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        LOGGER.info("Face embedding generated.")
        return embedding

