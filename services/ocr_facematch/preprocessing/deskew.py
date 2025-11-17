"""
Image deskew utilities leveraging OpenCV primitives.
"""

from __future__ import annotations

import cv2
import numpy as np

from services.ocr_facematch.utils.common import LOGGER


def estimate_skew_angle(image: np.ndarray) -> float:
    """
    Estimate skew angle through Hough transform or minAreaRect fallback.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 200, apertureSize=3)
    lines = cv2.HoughLines(edges, 1, np.pi / 180, 200)
    if lines is not None:
        angles = []
        for rho, theta in lines[:, 0]:
            angle = (theta - np.pi / 2) * 180 / np.pi
            if -45 <= angle <= 45:
                angles.append(angle)
        if angles:
            median_angle = float(np.median(angles))
            LOGGER.debug("Deskew angle from HoughLines: %.2f", median_angle)
            return median_angle

    coords = np.column_stack(np.where(gray > 0))
    if coords.size == 0:
        return 0.0
    rect = cv2.minAreaRect(coords)
    angle = rect[-1]
    LOGGER.debug("Deskew angle from minAreaRect: %.2f", angle)
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    return float(angle)


def deskew(image: np.ndarray) -> np.ndarray:
    """
    Rotate the image to correct skew.
    """
    angle = estimate_skew_angle(image)
    if np.isclose(angle, 0.0):
        return image
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        image,
        matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rotated

