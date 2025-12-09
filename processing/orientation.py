# processing/orientation.py

import cv2
import numpy as np
from processing.ocr_engine import run_ocr


def _score_image_for_ocr(image_bgr):
    """
    Run OCR on the given BGR image and return a numeric score
    based on confidence and text length.
    Higher score means better orientation.
    """
    # We can pass BGR directly; run_ocr will convert if needed
    ocr_items = run_ocr(image_bgr)

    score = 0.0
    for item in ocr_items:
        text = item.get("text", "") or ""
        conf = float(item.get("conf", 0.0))
        # Weight by text length so long random noise doesn't dominate
        score += conf * max(1, len(text))
    return score


def auto_orient(image_bgr):
    """
    Try 0°, 90°, 180°, 270° and pick the orientation
    with the best OCR score.

    Returns:
        best_image_bgr, best_score
    """
    candidates = []

    # 0 degrees (original)
    candidates.append(("0", image_bgr))

    # 90° clockwise
    img_90 = cv2.rotate(image_bgr, cv2.ROTATE_90_CLOCKWISE)
    candidates.append(("90", img_90))

    # 180°
    img_180 = cv2.rotate(image_bgr, cv2.ROTATE_180)
    candidates.append(("180", img_180))

    # 270° (90° counter-clockwise)
    img_270 = cv2.rotate(image_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    candidates.append(("270", img_270))

    best_score = -1e9
    best_image = image_bgr
    best_angle = "0"

    for angle_label, img in candidates:
        score = _score_image_for_ocr(img)
        if score > best_score:
            best_score = score
            best_image = img
            best_angle = angle_label

    # You might want to log/inspect best_angle during development
    # but we don't print in production to keep Streamlit clean.
    return best_image, best_score
