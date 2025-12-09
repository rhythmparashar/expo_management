import cv2
import numpy as np

def remove_logo_regions(image_bgr):
    """
    Very simple logo masking:
    - Find large, highly saturated colored blobs (likely logos)
    - Paint them white so OCR doesn't see garbage text
    """
    h, w = image_bgr.shape[:2]
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    h_ch, s_ch, v_ch = cv2.split(hsv)

    # High saturation, reasonably bright -> likely colored logo/graphics
    sat_mask = cv2.inRange(s_ch, 150, 255)
    val_mask = cv2.inRange(v_ch, 80, 255)
    mask = cv2.bitwise_and(sat_mask, val_mask)

    # Clean up mask
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    # Find largest blobs only
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return image_bgr

    total_area = h * w
    logo_candidate = np.zeros_like(mask)

    # Keep only big blobs (e.g. >2% of card area)
    for c in contours:
        area = cv2.contourArea(c)
        if area > 0.02 * total_area:
            cv2.drawContours(logo_candidate, [c], -1, 255, thickness=cv2.FILLED)

    # If nothing passes area filter, leave image untouched
    if cv2.countNonZero(logo_candidate) == 0:
        return image_bgr

    # Paint those regions white
    image_clean = image_bgr.copy()
    image_clean[logo_candidate == 255] = [255, 255, 255]
    return image_clean


def enhance_for_ocr(image_bgr):
    """
    Basic enhancement: logo masking, grayscale, resize, CLAHE.
    Returns grayscale image suitable for OCR.
    """
    # Remove big colored logos / graphics
    image_clean = remove_logo_regions(image_bgr)

    gray = cv2.cvtColor(image_clean, cv2.COLOR_BGR2GRAY)

    # Resize to height ~800 for better OCR if small
    h, w = gray.shape
    target_height = 800
    if h < target_height:
        scale = target_height / float(h)
        gray = cv2.resize(gray, (int(w * scale), target_height))

    # CLAHE for contrast enhancement
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_clahe = clahe.apply(gray)

    return gray_clahe


def get_binary_variant(gray_image):
    """
    Optional binary version (adaptive threshold).
    """
    bin_img = cv2.adaptiveThreshold(
        gray_image,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        10
    )
    return bin_img
