import easyocr
import numpy as np

# Initialize once (expensive)
_reader = None

def get_reader():
    global _reader
    if _reader is None:
        # Adjust languages as needed, e.g., ['en', 'hi'] etc.
        _reader = easyocr.Reader(['en'], gpu=False)
    return _reader

def run_ocr(gray_or_rgb_image):
    """
    gray_or_rgb_image: numpy array (single or 3-channel)
    returns: list of dicts: { 'bbox', 'text', 'conf' }
    """
    reader = get_reader()
    # EasyOCR expects RGB for 3-channel; grayscale is also accepted.
    if len(gray_or_rgb_image.shape) == 2:
        img_for_ocr = gray_or_rgb_image
    else:
        img_for_ocr = gray_or_rgb_image[:, :, ::-1]  # BGR -> RGB

    results = reader.readtext(img_for_ocr)
    # results: [ [bbox, text, confidence], ... ]
    parsed = []
    for bbox, text, conf in results:
        parsed.append({
            'bbox': bbox,
            'text': text.strip(),
            'conf': float(conf),
        })
    return parsed
