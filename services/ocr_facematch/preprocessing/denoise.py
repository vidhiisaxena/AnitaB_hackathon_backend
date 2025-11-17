"""
Denoising helpers for OCR pipeline.
"""

from __future__ import annotations

import cv2
import numpy as np


def denoise_gaussian(image: np.ndarray, kernel_size: int = 5, sigma: float = 0) -> np.ndarray:
    """
    Apply Gaussian blur to remove high-frequency noise.
    """
    ksize = (kernel_size, kernel_size)
    return cv2.GaussianBlur(image, ksize, sigmaX=sigma)


def denoise_bilateral(image: np.ndarray, diameter: int = 9) -> np.ndarray:
    """
    Apply bilateral filtering for edge-preserving denoising.
    """
    return cv2.bilateralFilter(image, diameter, 75, 75)

