
import streamlit as st
import torch
import torchvision.models as models
from PIL import Image
import joblib
import os

st.set_page_config(page_title="Tomato Yield Predictor", page_icon="🍅")

st.title("🍅 Tomato Yield Prediction")
st.write(
    "Upload a photograph of a tomato plant group to estimate "
    "its average recorded yield per plant."
)

MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "tomato_image_yield_model.joblib"
)

@st.cache_resource
def load_models():
    weights = models.EfficientNet_B0_Weights.DEFAULT
    vision = models.efficientnet_b0(weights=weights)
    vision.classifier = torch.nn.Identity()
    vision.eval()

    regressor = joblib.load(MODEL_PATH)

    return vision, weights.transforms(), regressor

vision, preprocess, regressor = load_models()

uploaded = st.file_uploader(
    "Upload a tomato group photograph",
    type=["jpg", "jpeg", "png"]
)

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, use_container_width=True)

    with st.spinner("Analysing photograph..."):
        tensor = preprocess(image).unsqueeze(0)

        with torch.no_grad():
            features = vision(tensor).numpy()

        prediction = float(regressor.predict(features)[0])
        prediction = max(0, prediction)

    st.subheader("Prediction")

    st.metric(
        "Estimated average yield per plant",
        f"{prediction:.2f} recorded yield units"
    )

    st.info(
        "This is an experimental group-photo-based estimate. "
        "The model was trained using group photographs and the "
        "corresponding average recorded yield per plant. "
        "It should not be interpreted as an individual plant measurement."
    )
