import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(
    page_title="EcoSort AI — Dry, Wet & E-Waste Identifier",
    page_icon="♻️",
    layout="wide",
)

# Replace this URL with your actual Teachable Machine model link before publishing
DEFAULT_TM_URL = "https://teachablemachine.withgoogle.com/models/YOUR_MODEL_ID/"

st.title("♻️ EcoSort AI — Dry, Wet & E-Waste Identifier")
st.caption("Dry Waste (Blue Bin) • Wet Waste (Green Bin) • E-Waste (Special Drop-Off)")

col1, col2, col3 = st.columns(3)
with col1:
    st.info("**Dry Waste → Blue Bin**\n\nPlastic, paper, cardboard, metal & glass")
with col2:
    st.success("**Wet Waste → Green Bin**\n\nFood scraps, peels, tea leaves & leaves")
with col3:
    st.warning("**E-Waste → Special Drop-Off**\n\nPhones, cables, batteries & electronics")

model_url = DEFAULT_TM_URL.strip()
if not model_url.endswith("/"):
    model_url = model_url + "/"

js_code = (
    '<script src="https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@1.3.1/dist/tf.min.js"></script>'
    '<script src="https://cdn.jsdelivr.net/npm/@teachablemachine/image@0.8.3/dist/teachablemachine-image.min.js"></script>'
    "<script>"
    'const URL = "' + model_url + '";'
    "let model, webcam, labelContainer, maxPredictions;"
    "function getPalette(label) {"
    "  const t = String(label || '').toLowerCase();"
    "  if (t.indexOf('e-waste') !== -1 || t.indexOf('ewaste') !== -1 || t.indexOf('e waste') !== -1 || t.indexOf('electronic') !== -1 || t.indexOf('battery') !== -1 || t.indexOf('cable') !== -1) {"
    "    return { text: '#4338ca', bar: '#4f46e5' };"
    "  }"
    "  if (t.indexOf('wet') !== -1 || t.indexOf('organic') !== -1 || t.indexOf('food') !== -1 || t.indexOf('compost') !== -1 || t.indexOf('peel') !== -1) {"
    "    return { text: '#15803d', bar: '#16a34a' };"
    "  }"
    "  if (t.indexOf('dry') !== -1
