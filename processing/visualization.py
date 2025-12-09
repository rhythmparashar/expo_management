import cv2
import numpy as np

def draw_ocr_boxes_on_gray(gray_image, ocr_items):
    """
    Draws green OCR bounding boxes + text labels
    on the grayscale image to visualize OCR detection.
    """
    if len(gray_image.shape) == 2:
        vis = cv2.cvtColor(gray_image, cv2.COLOR_GRAY2BGR)
    else:
        vis = gray_image.copy()

    for item in ocr_items:
        bbox = np.array(item["bbox"], dtype=int)

        # Draw polygon box
        cv2.polylines(vis, [bbox], True, (0, 255, 0), 2)

        # Draw label text
        x_min = int(min(p[0] for p in bbox))
        y_min = int(min(p[1] for p in bbox))
        label = item["text"][:15]
        cv2.putText(vis, label, (x_min, y_min - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (0, 255, 0), 1)
    return vis
