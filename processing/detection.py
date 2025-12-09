import cv2
import numpy as np

def order_points(pts):
    # pts: 4x2 array
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]  # top-left
    rect[2] = pts[np.argmax(s)]  # bottom-right

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # top-right
    rect[3] = pts[np.argmax(diff)]  # bottom-left

    return rect

def four_point_transform(image, pts):
    rect = order_points(pts)
    (tl, tr, br, bl) = rect

    widthA = np.linalg.norm(br - bl)
    widthB = np.linalg.norm(tr - tl)
    maxWidth = int(max(widthA, widthB))

    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)
    maxHeight = int(max(heightA, heightB))

    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]], dtype="float32")

    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))

    return warped

def detect_and_crop_card(image_bgr):
    """
    image_bgr: OpenCV BGR image
    returns: cropped BGR image of card (or original if detection fails)
    """
    orig = image_bgr.copy()
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    # Resize for faster processing
    ratio = 800.0 / max(h, w)
    if ratio < 1.0:
        gray_small = cv2.resize(gray, (int(w * ratio), int(h * ratio)))
        image_small = cv2.resize(image_bgr, (int(w * ratio), int(h * ratio)))
    else:
        gray_small = gray
        image_small = image_bgr

    # Blur + edges
    gray_blur = cv2.GaussianBlur(gray_small, (5, 5), 0)
    edges = cv2.Canny(gray_blur, 75, 200)

    # Find contours
    contours, _ = cv2.findContours(edges.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]

    card_contour = None
    for c in contours:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4:
            # Check aspect ratio / area roughly
            area = cv2.contourArea(approx)
            if area < 0.1 * gray_small.shape[0] * gray_small.shape[1]:
                continue
            card_contour = approx
            break

    if card_contour is None:
        # Fallback: return original
        return orig

    pts = card_contour.reshape(4, 2).astype("float32") / ratio
    warped = four_point_transform(orig, pts)
    return warped
