
import streamlit as st
import numpy as np
from PIL import Image
from pathlib import Path
import tensorflow as tf

st.set_page_config(
    page_title="ThermalSense",
    page_icon="🌡️",
    layout="centered"
)

MODEL_PATH = Path("models/thermalsense_cnn.keras")

st.title("🌡️ ThermalSense")
st.subheader("Deep Learning-Based Thermal Anomaly Detection")

st.write("Upload a thermal image to check for possible abnormal temperature patterns.")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return tf.keras.models.load_model(MODEL_PATH)

uploaded = st.file_uploader(
    "Upload a thermal image",
    type=["png", "jpg", "jpeg"]
)

model = load_model()

if model is None:
    st.warning(
        "Model not found. Run generate_demo_dataset.py "
        "and train_model.py first."
    )

elif uploaded:
    image = Image.open(uploaded).convert("RGB")

    st.image(
        image,
        caption="Uploaded Thermal Image",
        use_container_width=True
    )

    resized = image.resize((64, 64))

    # Keep pixel values in 0-255.
    # Model already contains Rescaling(1./255).
    arr = np.asarray(resized, dtype=np.float32)

    prediction = float(
        model.predict(
            np.expand_dims(arr, axis=0),
            verbose=0
        )[0][0]
    )

    # Dataset classes: anomaly=0, normal=1
    anomaly_score = 1.0 - prediction

    st.metric(
        "Anomaly Score",
        f"{anomaly_score:.2%}"
    )

    if anomaly_score >= 0.5:
        st.error("Possible Thermal Anomaly Detected!")
    else:
        st.success("No Anomaly Pattern Detected.")

    st.caption(
        "This is an experimental screening demo, "
        "not a certified thermal inspection."
    )

else:
    st.info("Upload a thermal image to begin.")
