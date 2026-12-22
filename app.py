import streamlit as st
import numpy as np
from PIL import Image
from pathlib import Path
import tensorflow as tf

st.set_page_config(page_title="ThermalSense", page_icon="🌡️", layout="centered")
MODEL_PATH = Path("models/thermalsense_cnn.keras")

st.title("🌡️ ThermalSense")
st.subheader("Deep Learning-Based Thermal Anomaly Detection")
st.write("Upload a thermal image to screen it for a possible abnormal temperature pattern.")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return tf.keras.models.load_model(MODEL_PATH)

uploaded = st.file_uploader("Upload a thermal image", type=["png", "jpg", "jpeg"])

model = load_model()
if model is None:
    st.warning("Model not found. First run: python generate_demo_dataset.py and then python train_model.py")
elif uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded thermal image", use_container_width=True)
    resized = image.resize((64, 64))
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    prediction = float(model.predict(np.expand_dims(arr, axis=0), verbose=0)[0][0])
    st.metric("Anomaly score", f"{prediction:.2%}")
    if prediction >= 0.5:
        st.error("Possible thermal anomaly detected. Please arrange a proper inspection.")
    else:
        st.success("No anomaly pattern detected by this demo model.")
    st.caption("This is a screening demo, not a certified thermal inspection. Results depend on training data and camera calibration.")
elif uploaded is None and model is not None:
    st.info("Choose a thermal image above to begin.")
