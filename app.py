
import streamlit as st
import numpy as np
import torch
import matplotlib.pyplot as plt

from PIL import Image
from pathlib import Path
from functools import lru_cache
from torchvision.models import resnet18, ResNet18_Weights
from torchvision.models.feature_extraction import create_feature_extractor
from sklearn.neighbors import NearestNeighbors
import torch.nn.functional as F


# ---------------- CONFIGURATION ----------------

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "patchcore_models"

IMAGE_SIZE = 256
DEVICE = torch.device("cpu")

CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid",
    "hazelnut", "leather", "metal_nut", "pill", "screw",
    "tile", "toothbrush", "transistor", "wood", "zipper"
]

st.set_page_config(
    page_title="PatchCore AI | Quality Inspector",
    page_icon="🏭",
    layout="wide"
)


# ---------------- INDUSTRIAL DASHBOARD STYLE ----------------

st.markdown("""
<style>
.stApp {
    background-color: #101820;
    color: #F2F5F7;
}
[data-testid="stSidebar"] {
    background-color: #172630;
}
h1, h2, h3, p, label {
    color: #F2F5F7 !important;
}
div.stButton > button {
    background-color: #00A6A6;
    color: white;
    border-radius: 8px;
    border: none;
    font-weight: bold;
    height: 45px;
}
.metric-card {
    background-color: #1D303C;
    padding: 18px;
    border-radius: 10px;
    border: 1px solid #304653;
}
</style>
""", unsafe_allow_html=True)


# ---------------- LOAD RESNET18 ----------------

@st.cache_resource
def load_feature_extractor():
    weights = ResNet18_Weights.DEFAULT
    backbone = resnet18(weights=weights)

    extractor = create_feature_extractor(
        backbone,
        return_nodes={
            "layer2": "layer2",
            "layer3": "layer3"
        }
    )

    extractor = extractor.to(DEVICE)
    extractor.eval()

    return extractor


# ---------------- IMAGE PREPROCESSING ----------------

def preprocess_image(image):
    image = image.convert("RGB")
    image = image.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.BILINEAR
    )

    array = np.asarray(image, dtype=np.float32) / 255.0

    tensor = torch.from_numpy(array).permute(2, 0, 1)

    mean = torch.tensor(
        [0.485, 0.456, 0.406]
    ).view(3, 1, 1)

    std = torch.tensor(
        [0.229, 0.224, 0.225]
    ).view(3, 1, 1)

    return ((tensor - mean) / std).unsqueeze(0)


# ---------------- FEATURE EXTRACTION ----------------

@torch.inference_mode()
def extract_features(batch, extractor):
    batch = batch.to(DEVICE)

    features = extractor(batch)

    feature2 = features["layer2"]
    feature3 = features["layer3"]

    feature3 = F.interpolate(
        feature3,
        size=feature2.shape[-2:],
        mode="bilinear",
        align_corners=False
    )

    combined = torch.cat(
        [feature2, feature3],
        dim=1
    )

    combined = combined.permute(0, 2, 3, 1)

    combined = combined.reshape(
        combined.shape[0],
        -1,
        combined.shape[-1]
    )

    return combined.cpu().numpy().astype(np.float32)


# ---------------- LOAD CATEGORY MEMORY BANK ----------------

@st.cache_resource
def load_detector(category):
    memory_path = MODEL_DIR / f"{category}_memory.npy"

    if not memory_path.exists():
        raise FileNotFoundError(
            f"Memory bank not found: {memory_path}"
        )

    memory_bank = np.load(
        memory_path,
        allow_pickle=False
    )

    detector = NearestNeighbors(
        n_neighbors=1,
        algorithm="auto",
        metric="euclidean",
        n_jobs=-1
    )

    detector.fit(memory_bank)

    return detector


# ---------------- PREDICT ANOMALY ----------------

def predict_image(image, detector, extractor):
    batch = preprocess_image(image)

    features = extract_features(batch, extractor)
    features = features[0]

    distances, _ = detector.kneighbors(
        features,
        return_distance=True
    )

    anomaly_map = distances.reshape(32, 32)

    anomaly_tensor = torch.tensor(
        anomaly_map,
        dtype=torch.float32
    ).unsqueeze(0).unsqueeze(0)

    anomaly_map = F.interpolate(
        anomaly_tensor,
        size=(IMAGE_SIZE, IMAGE_SIZE),
        mode="bilinear",
        align_corners=False
    )[0, 0].numpy()

    image_score = float(anomaly_map.max())

    return anomaly_map, image_score


# ---------------- DASHBOARD ----------------

st.title("🏭 PatchCore AI")
st.caption("INDUSTRIAL QUALITY INSPECTION | AI-POWERED ANOMALY DETECTION")

st.markdown("---")

with st.sidebar:
    st.title("Inspection Panel")

    page = st.radio(
        "Navigation",
        ["Dashboard", "Defect Inspection", "About"]
    )

    st.markdown("---")
    st.caption("MODEL: PatchCore-inspired")
    st.caption("BACKBONE: ResNet18")
    st.caption("DEVICE: CPU")


if page == "Dashboard":

    st.subheader("Industrial Quality Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Product Categories", "15")
    col2.metric("Memory Banks", "15")
    col3.metric("Feature Extractor", "ResNet18")

    st.markdown("---")

    st.subheader("Available Inspection Categories")

    st.write(", ".join(CATEGORIES))

    st.info(
        "Select Defect Inspection from the sidebar "
        "to test a product image."
    )


elif page == "Defect Inspection":

    st.subheader("Product Defect Inspection")

    col1, col2 = st.columns([1, 1])

    with col1:
        category = st.selectbox(
            "Select product category",
            CATEGORIES
        )

        uploaded_file = st.file_uploader(
            "Upload a product image",
            type=["png", "jpg", "jpeg"]
        )

        inspect = st.button(
            "Run AI Inspection",
            use_container_width=True
        )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")

        with col2:
            st.image(
                image,
                caption="Uploaded product image",
                use_container_width=True
            )

        if inspect:
            try:
                with st.spinner("Analysing image..."):
                    extractor = load_feature_extractor()
                    detector = load_detector(category)

                    anomaly_map, score = predict_image(
                        image,
                        detector,
                        extractor
                    )

                st.markdown("---")
                st.subheader("Inspection Results")

                result1, result2 = st.columns(2)

                result1.metric(
                    "Anomaly Score",
                    f"{score:.4f}"
                )

                result2.metric(
                    "Selected Category",
                    category.replace("_", " ").title()
                )

                fig, ax = plt.subplots(figsize=(7, 5))

                heatmap = ax.imshow(
                    anomaly_map,
                    cmap="jet"
                )

                ax.set_title("Anomaly Heatmap")
                ax.axis("off")
                fig.colorbar(heatmap, ax=ax)

                st.pyplot(fig)
                plt.close(fig)

                st.caption(
                    "Higher anomaly scores indicate greater "
                    "deviation from the normal training features. "
                    "No validated normal/defect threshold is "
                    "configured yet."
                )

            except Exception as error:
                st.error(f"Inspection failed: {error}")


elif page == "About":

    st.subheader("About This Project")

    st.write("""
    PatchCore AI is an industrial visual anomaly detection
    application built using a PatchCore-inspired pipeline.

    It uses pretrained ResNet18 features and category-specific
    memory banks generated from the MVTec AD dataset.

    The application compares image patch features against
    normal training features and generates an anomaly heatmap.
    """)

    st.markdown("**Technologies**")
    st.write(
        "Python | PyTorch | ResNet18 | Scikit-learn | "
        "NumPy | Streamlit | Matplotlib"
    )
