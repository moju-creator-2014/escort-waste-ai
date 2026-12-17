import os
import shutil
import streamlit as st
import streamlit.components.v1 as components

# Clear stale __pycache__ if present so old bytecode never lingers
cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "__pycache__")
if os.path.isdir(cache_dir):
    shutil.rmtree(cache_dir, ignore_errors=True)

st.set_page_config(
    page_title="EcoSort AI — Dry, Wet & E-Waste Identifier",
    page_icon="♻️",
    layout="wide",
)

# Put your actual Teachable Machine shareable URL here once before publishing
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

parts = [
    '<div style="font-family:sans-serif;padding:18px;border:1px solid #bbf7d0;border-radius:14px;background:#f0fdf4;">',
    '<button id="startBtn" onclick="init()" style="padding:11px 20px;border:0;border-radius:9px;background:#15803d;color:#fff;font-weight:700;font-size:15px;cursor:pointer;">Start Webcam</button>',
    '<div id="statusMsg" style="margin-top:10px;font-weight:700;color:#166534;">Ready — tap Start Webcam to scan</div>',
    '<div style="display:flex;gap:22px;flex-wrap:wrap;margin-top:14px;align-items:flex-start;">',
    '<div id="webcam-container" style="border-radius:12px;overflow:hidden;border:2px solid #86efac;background:#fff;"></div>',
    '<div id="label-container" style="flex:1;min-width:250px;background:#fff;padding:14px 16px;border-radius:12px;border:1px solid #dcfce7;"></div>',
    "</div></div>",
    '<script src="https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@1.3.1/dist/tf.min.js"></script>',
    '<script src="https://cdn.jsdelivr.net/npm/@teachablemachine/image@0.8.3/dist/teachablemachine-image.min.js"></script>',
    "<script>",
    f'const TM_MODEL_URL = "{model_url}";',
    "let tmModel, tmWebcam, tmLabels, tmCount;",
    "function pickColor(rawName) {",
    "  const s = String(rawName || '').toLowerCase();",
    "  const ew = ['e-waste', 'ewaste', 'electronic', 'battery', 'cable'];",
    "  if (ew.some((k) => s.includes(k))) return ['#4338ca', '#4f46e5'];",
    "  const wet = ['wet', 'organic', 'food', 'compost', 'peel'];",
    "  if (wet.some((k) => s.includes(k))) return ['#15803d', '#16a34a'];",
    "  const dry = ['dry', 'plastic', 'paper', 'cardboard', 'metal', 'glass'];",
    "  if (dry.some((k) => s.includes(k))) return ['#0369a1', '#0284c7'];",
    "  return ['#475569', '#64748b'];",
    "}",
    "async function init() {",
    "  const btn = document.getElementById('startBtn');",
    "  const msg = document.getElementById('statusMsg');",
    "  btn.innerText = 'Loading scanner...';",
    "  msg.innerText = 'Connecting AI model and camera...';",
    "  try {",
    "    tmModel = await tmImage.load(TM_MODEL_URL + 'model.json', TM_MODEL_URL + 'metadata.json');",
    "    tmCount = tmModel.getTotalClasses();", ]
