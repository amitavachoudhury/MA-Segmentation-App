
from pathlib import Path
import io

import numpy as np
import streamlit as st
import torch
from PIL import Image
from huggingface_hub import hf_hub_download

from src.models import build_model
from src.data import letterbox
from src.quantify import quantify


# --------------------------------------------------
# Application configuration
# --------------------------------------------------

st.set_page_config(
    page_title="M-A Segmentation",
    layout="wide"
)

st.title("M–A Constituent Segmentation and Quantitative Analysis")
st.caption("Binary segmentation: M–A constituent versus background")
# --------------------------------------------------
# Documentaion
# --------------------------------------------------
st.markdown(
    """
    <a href="https://raw.githubusercontent.com/Amitava85/MA-Segmentation-App/main/docs/docu.pdf"
       target="_blank"
       style="color:#1f77b4; font-weight:bold; text-decoration:none;">
       📘 Read Documentation
    </a>
    """,
    unsafe_allow_html=True
)

# --------------------------------------------------
# Hugging Face model repository
# --------------------------------------------------

REPO_ID = "Amitava85/ma-segmentation-models"

MODEL_FILES = [
    "UNet_best.pth",
    "AttentionUNet_best.pth",
    "DeepLabV3Plus_best.pth"
]

device = "cuda" if torch.cuda.is_available() else "cpu"


# --------------------------------------------------
# Download and load selected model
# --------------------------------------------------

@st.cache_resource
def load_model(model_filename, device):

    checkpoint_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=f"models/{model_filename}",
        repo_type="model"
    )

    ck = torch.load(
        checkpoint_path,
        map_location=device
    )

    model = build_model(
        ck["architecture"]
    ).to(device)

    model.load_state_dict(ck["model"])
    model.eval()

    return model, ck


# --------------------------------------------------
# Model selection
# --------------------------------------------------

choice = st.selectbox(
    "Select Segmentation Model",
    MODEL_FILES
)

try:
    with st.spinner(f"Loading {choice}..."):
        model, ck = load_model(choice, device)

    st.success(f"Model loaded successfully: {choice}")

except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()



# --------------------------------------------------
# Image upload and calibration
# --------------------------------------------------

up = st.file_uploader(
    "Upload SEM image",
    type=["tif", "tiff", "png", "jpg", "jpeg"]
)

scale = st.number_input(
    "Calibration in µm/pixel (0 if unknown)",
    min_value=0.0,
    value=0.0,
    step=0.001
)

threshold = st.slider(
    "Probability threshold",
    0.05,
    0.95,
    float(ck["threshold"]),
    0.05
)


# --------------------------------------------------
# Image segmentation and analysis
# --------------------------------------------------

if up:

    original = Image.open(up).convert("RGB")

    inp = letterbox(original, ck["size"])

    arr = np.asarray(inp)

    x = (
        torch.from_numpy(arr)
        .permute(2, 0, 1)
        .float()[None] / 255
    )

    with torch.no_grad():

        prob = torch.sigmoid(
            model(x.to(device))
        )[0, 0].cpu().numpy()

    mask = (prob >= threshold).astype("uint8")


    # --------------------------------------------------
    # Generate prediction overlay
    # --------------------------------------------------

    overlay = arr.copy()
    overlay[mask > 0] = [255, 30, 30]

    blended = (
        0.55 * arr + 0.45 * overlay
    ).clip(0, 255).astype("uint8")


    # --------------------------------------------------
    # Display original and predicted image
    # --------------------------------------------------

    a, b = st.columns(2)

    a.image(
        original,
        caption="Original SEM image",
        use_container_width=True
    )

    b.image(
        blended,
        caption="M-A prediction overlay (model resolution)",
        use_container_width=True
    )


    # --------------------------------------------------
    # Quantitative morphology analysis
    # --------------------------------------------------

    summary, table = quantify(
        mask,
        scale if scale > 0 else None
    )


    # --------------------------------------------------
    # Display summary results
    # --------------------------------------------------

    c = st.columns(3)

    c[0].metric(
        "M-A area fraction",
        f"{summary['MA_area_fraction_percent']:.2f}%"
    )

    c[1].metric(
        "Connected regions",
        summary["island_count"]
    )

    c[2].metric(
        "Mean region area",
        f"{summary['mean_island_area_px2']:.1f} px²"
    )


    st.info(
        "Physical dimensions require a valid µm/pixel calibration. "
        "Connected regions may merge when neighbouring islands touch."
    )


    # --------------------------------------------------
    # Download predicted mask
    # --------------------------------------------------

    buf = io.BytesIO()

    Image.fromarray(mask * 255).save(
        buf,
        format="PNG"
    )

    st.download_button(
        "Download predicted mask",
        buf.getvalue(),
        "predicted_MA_mask.png",
        "image/png"
    )


    # --------------------------------------------------
    # Display morphology measurements
    # --------------------------------------------------

    st.subheader("M-A Island Morphological Measurements")

    st.dataframe(
        table,
        use_container_width=True
    )


    # --------------------------------------------------
    # Download measurements CSV
    # --------------------------------------------------

    st.download_button(
        "Download island measurements CSV",
        table.to_csv(index=False),
        "MA_measurements.csv",
        "text/csv"
    )
    
