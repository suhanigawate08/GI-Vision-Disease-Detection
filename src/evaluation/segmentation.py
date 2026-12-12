"""Segmentation utilities for lesion masks.

Provides a simple binary lesion segmentation based on Otsu's thresholding on the grayscale
version of the image. This lightweight implementation avoids heavy external dependencies
(e.g., MedSAM) while producing a mask that can be combined with Grad-CAM++ heatmaps.
"""

import numpy as np
from PIL import Image


def otsu_threshold(gray: np.ndarray) -> int:
    """Return Otsu's threshold for a 2‑D grayscale image.

    Parameters
    ----------
    gray: np.ndarray
        Grayscale image array with values in [0, 255].
    """
    hist, _ = np.histogram(gray.ravel(), bins=256, range=(0, 256))
    total = gray.size
    sumB = 0.0
    wB = 0.0
    maximum = 0.0
    sum1 = np.dot(np.arange(256), hist)
    thresh = 0
    for i in range(256):
        wB += hist[i]
        if wB == 0:
            continue
        wF = total - wB
        if wF == 0:
            break
        sumB += i * hist[i]
        mB = sumB / wB
        mF = (sum1 - sumB) / wF
        var_between = wB * wF * (mB - mF) ** 2
        if var_between > maximum:
            maximum = var_between
            thresh = i
    return thresh

def generate_mask(image: Image.Image) -> Image.Image:
    """Generate a binary lesion mask for the given PIL image.
    Returns a single‑channel (L) image where 255 indicates lesion.
    """
    gray = np.array(image.convert('L'))
    thr = otsu_threshold(gray)
    binary = (gray >= thr).astype(np.uint8) * 255
    return Image.fromarray(binary, mode='L')

