import streamlit as st
from PIL import Image, ImageChops, ImageEnhance, ExifTags
import numpy as np
import cv2
import io

st.set_page_config(page_title="AI Image Forensic Lab", layout="wide")
st.title("🔍 AI Image & Provenance Forensic Lab")
st.write("Compare a **Real Photo** against an **AI-Generated Image** under the hood.")

def get_metadata(img):
    info = {}
    # Check PNG text chunks (where AI generators often hide prompts/parameters)
    if img.info:
        for k, v in img.info.items():
            if k not in ['icc_profile', 'exif']:
                info[f"PNG Info - {k}"] = str(v)[:200]
    # Check standard camera EXIF data
    exif_data = img.getexif()
    if exif_data:
        for tag_id, value in exif_data.items():
            tag = ExifTags.TAGS.get(tag_id, tag_id)
            info[f"EXIF - {tag}"] = str(value)[:200]
    return info if info else {"Status": "No EXIF or generation metadata found (stripped or synthetic)."}

def compute_ela(img, quality=90):
    img_rgb = img.convert("RGB")
    buffer = io.BytesIO()
    img_rgb.save(buffer, "JPEG", quality=quality)
    buffer.seek(0)
    resaved = Image.open(buffer)
    ela_img = ImageChops.difference(img_rgb, resaved)
    extrema = ela_img.getextrema()
    max_diff = max([ex[1] for ex in extrema]) or 1
    scale = 255.0 / max_diff
    return ImageEnhance.Brightness(ela_img).enhance(scale)

def compute_fft(img):
    gray = np.array(img.convert("L"))
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    magnitude = 20 * np.log(np.abs(fshift) + 1)
    magnitude = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    return Image.fromarray(magnitude)

col1, col2 = st.columns(2)
with col1:
    real_file = st.file_uploader("Upload Real Photo (Camera/Phone)", type=["jpg", "jpeg", "png"])
with col2:
    ai_file = st.file_uploader("Upload AI-Generated Image", type=["jpg", "jpeg", "png"])

if real_file and ai_file:
    real_img = Image.open(real_file)
    ai_img = Image.open(ai_file)

    tab1, tab2, tab3 = st.tabs(["1. Visual Comparison", "2. Metadata & Provenance", "3. Pixel Forensics (ELA & FFT)"])

    with tab1:
        c1, c2 = st.columns(2)
        c1.image(real_img, caption="Real Photo", use_container_width=True)
        c2.image(ai_img, caption="AI-Generated Image", use_container_width=True)

    with tab2:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Real Photo Metadata")
            st.json(get_metadata(real_img))
        with c2:
            st.subheader("AI Image Metadata")
            st.json(get_metadata(ai_img))

    with tab3:
        st.subheader("Error Level Analysis (Compression Artifacts)")
        c1, c2 = st.columns(2)
        c1.image(compute_ela(real_img), caption="Real Photo ELA", use_container_width=True)
        c2.image(compute_ela(ai_img), caption="AI Image ELA", use_container_width=True)

        st.subheader("Frequency Spectrum (FFT Noise Grid)")
        c3, c4 = st.columns(2)
        c3.image(compute_fft(real_img), caption="Real Photo Frequency", use_container_width=True)
        c4.image(compute_fft(ai_img), caption="AI Image Frequency", use_container_width=True)
