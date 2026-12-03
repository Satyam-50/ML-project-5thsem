"""Small reusable visualizations for binary segmentation outputs."""
import numpy as np


def mask_overlay(truth: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    truth = np.asarray(truth, dtype=bool)
    prediction = np.asarray(prediction, dtype=bool)
    if truth.shape != prediction.shape or truth.ndim != 2:
        raise ValueError("Truth and prediction must be aligned 2D masks")
    overlay = np.zeros((*truth.shape, 3), dtype=np.uint8)
    overlay[prediction & truth] = [46, 204, 113]
    overlay[~prediction & truth] = [231, 76, 60]
    overlay[prediction & ~truth] = [243, 156, 18]
    return overlay
