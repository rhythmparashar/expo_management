import os
import io
import datetime
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from processing.orientation import auto_orient
from processing.detection import detect_and_crop_card
from processing.preprocessing import enhance_for_ocr
from processing.ocr_engine import run_ocr
from processing.extraction import extract_fields
from processing.visualization import draw_ocr_boxes_on_gray


DATA_DIR = "data"
CARDS_DIR = os.path.join(DATA_DIR, "input_cards")
CSV_PATH = os.path.join(DATA_DIR, "leads.csv")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(CARDS_DIR, exist_ok=True)

st.set_page_config(page_title="Business Card Scanner", layout="wide")

st.title("📇 Business Card Scanner (Free, Local)")

st.write(
    "Upload a business card image. The app will detect, crop, run OCR, "
    "extract contact details, and append them to a CSV file."
)

uploaded_file = st.file_uploader(
    "Upload card image (JPG, PNG)", type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    # Load as OpenCV image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if image_bgr is None:
        st.error("Could not read image. Please try another file.")
        st.stop()

    # Optionally save original input image
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    img_filename = f"card_{timestamp}.png"
    img_path = os.path.join(CARDS_DIR, img_filename)
    cv2.imwrite(img_path, image_bgr)

    st.subheader("1️⃣ Detected card region")
    cropped_bgr = detect_and_crop_card(image_bgr)
    cropped_rgb = cv2.cvtColor(cropped_bgr, cv2.COLOR_BGR2RGB)
    st.image(cropped_rgb, caption="Detected & cropped card", use_column_width=True)

    # 🔄 Auto-orient the cropped card
    oriented_bgr, orient_score = auto_orient(cropped_bgr)
    oriented_rgb = cv2.cvtColor(oriented_bgr, cv2.COLOR_BGR2RGB)
    st.subheader("2️⃣ Orientation-corrected card")
    st.image(oriented_rgb, caption="Best orientation for OCR", use_column_width=True)

    st.subheader("3️⃣ Preprocessed image for OCR")
    gray = enhance_for_ocr(oriented_bgr)
    st.image(gray, caption="Enhanced grayscale for OCR", use_column_width=True, clamp=True)

    # OCR
    with st.spinner("Running OCR..."):
        ocr_items = run_ocr(gray)

    st.subheader("4️⃣ OCR bounding boxes")
    vis_img = draw_ocr_boxes_on_gray(gray, ocr_items)
    st.image(vis_img, caption="OCR bounding boxes on processed image", use_column_width=True)

    # Then continue with raw text display + extraction...

    st.image(gray, caption="Enhanced grayscale for OCR", use_column_width=True, clamp=True)

    # OCR
    with st.spinner("Running OCR..."):
        ocr_items = run_ocr(gray)

    st.subheader("3️⃣ OCR bounding boxes")
    vis_img = draw_ocr_boxes_on_gray(gray, ocr_items)
    st.image(vis_img, caption="OCR bounding boxes on processed image", use_column_width=True)


    # Show raw OCR text
    st.subheader("3️⃣ Raw OCR result")
    raw_text_joined = "\n".join([item['text'] for item in ocr_items if item['text']])
    st.text_area("OCR Text", raw_text_joined, height=200)

    # Extraction
    extracted = extract_fields(ocr_items)

    st.subheader("4️⃣ Extracted fields (edit before saving)")

    col1, col2 = st.columns(2)

    with col1:
        name = st.text_input("Name", extracted["name"])
        company = st.text_input("Company", extracted["company"])
        job_title = st.text_input("Job Title", extracted["job_title"])
        email_primary = st.text_input("Primary Email", extracted["email_primary"])
        email_secondary = st.text_input("Secondary Email", extracted["email_secondary"])
        phone_primary = st.text_input("Primary Phone", extracted["phone_primary"])
        phone_secondary = st.text_input("Secondary Phone", extracted["phone_secondary"])

    with col2:
        website = st.text_input("Website", extracted["website"])
        address_full = st.text_area("Address", extracted["address_full"], height=80)
        social_linkedin = st.text_input("LinkedIn", extracted["social_linkedin"])
        social_twitter = st.text_input("Twitter", extracted["social_twitter"])
        social_other = st.text_area("Other Socials", extracted["social_other"], height=80)
        raw_text = st.text_area("Raw Text (stored)", extracted["raw_text"], height=120)

    if st.button("💾 Save to CSV"):
        row = {
            "timestamp": timestamp,
            "image_path": img_path,
            "name": name,
            "company": company,
            "job_title": job_title,
            "email_primary": email_primary,
            "email_secondary": email_secondary,
            "phone_primary": phone_primary,
            "phone_secondary": phone_secondary,
            "website": website,
            "address_full": address_full,
            "social_linkedin": social_linkedin,
            "social_twitter": social_twitter,
            "social_other": social_other,
            "raw_text": raw_text,
        }

        # Append to CSV (create if not exists)
        if os.path.exists(CSV_PATH):
            df = pd.read_csv(CSV_PATH)
            df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
        else:
            df = pd.DataFrame([row])

        df.to_csv(CSV_PATH, index=False)
        st.success(f"Saved to {CSV_PATH}")

        st.dataframe(df.tail(5))
else:
    st.info("👆 Upload a business card image to get started.")
