import base64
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

# Base64-encoded scanner HTML/JS so Python never parses inner quotes or brackets
SCANNER_B64 = (
    "PGRpdiBzdHlsZT0iZm9udC1mYW1pbHk6SW50ZXIsc3lzdGVtLXVpLC1hcHBsZS1zeXN0ZW0sc2Fucy1zZXJpZjtwYWRkaW5nOjE4cHg7Ym9yZGVyOjFweCBzb2xpZCAjYmJmN2QwO2JvcmRlci1yYWRpdXM6MTRweDtiYWNrZ3JvdW5kOiNmMGZkZjQ7Ij4K"
    "ICA8YnV0dG9uIGlkPSJzdGFydEJ0biIgb25jbGljaz0iaW5pdCgpIiBzdHlsZT0icGFkZGluZzoxMXB4IDIw Discharge;Ym9yZGVyOjA7Ym9yZGVyLXJhZGl1czo5cHg7YmFja2dyb3VuZDojMTU4MDNkO2NvbG9yOiNmZmZmZmY7Zm9udC13ZWlnaHQ6NzAwO2ZvbnQtc2l6ZToxNXB4O2N1cnNvcjpwb2ludGVyOyI+"
    "U3RhcnQgV2ViY2FtCiAgPC9idXR0b24+CiAgPGRpdiBpZD0ic3RhdHVzTXNnIiBzdHlsZT0ibWFyZ2luLXRvcDoxMHB4O2ZvbnQtd2VpZ2h0OjcwMDtjb2xvcjojMTY2NTM0OyI+"
    "UmVhZHkg4oCUIHRhcCBTdGFydCBXZWJjYW0gdG8gc2NhbgogIDwvZGl2PgogIDxkaXYgc3R5bGU9ImRpc3BsYXk6ZmxleDtnYXA6MjJweDtmbGV4LXdyYXA6d3JhcDttYXJnaW4tdG9wOjE0cHg7YWxpZ24taXRlbXM6ZmxleC1zdGFydDsiPgogICAgPGRpdiBpZD0id2ViY2FtLWNvbnRhaW5lciIgc3R5bGU9ImJvcmRlci1yYWRpdXM6MTJweDtvdmVyZmxvdzpoaWRkZW47Ym9yZGVyOjJweCBzb2xpZCAjODZlZmFjO2JhY2tncm91bmQ6I2ZmZmZmZjsiPjwvZGl2PgogICAgPGRpdiBpZD0ibGFiZWwtY29udGFpbmVyIiBzdHlsZT0iZmxleDoxO21pbi13aWR0aDoyNTBweDtiYWNrZ3JvdW5kOiNmZmZmZmY7cGFkZGluZzoxNHB4IDE2cHg7Ym9yZGVyLXJhZGl1czoxMnB4O2JvcmRlcg=="
    "OjFweCBzb2xpZCAjZGNmY2U3OyI+PC9kaXY+CiAgPC9kaXY+CjwvZGl2Pgo="
)

# Build clean HTML directly in Python without nested quote escaping
parts = [
    '<div style="font-family:Inter,system-ui,sans-serif;padding:18px;border:1px solid #bbf7d0;border-radius:14px;background:#f0fdf4;">',
    '<button id="startBtn" onclick="init()" style="padding:11px 20px;border:0;border-radius:9px;background:#15803d;color:#ffffff;font-weight:700;font-size:15px;cursor:pointer;">Start Webcam</button>',
    '<div id="statusMsg" style="margin-top:10px;font-weight:700;color:#166534;">Ready — tap Start Webcam to scan</div>',
    '<div style="display:flex;gap:22px;flex-wrap:wrap;margin-top:14px;align-items:flex-start;">',
    '<div id="webcam-container" style="border-radius:12px;overflow:hidden;border:2px solid #86efac;background:#ffffff;"></div>',
    '<div id="label-container" style="flex:1;min-width:250px;background:#ffffff;padding:14px 16px;border-radius:12px;border:1px solid #dcfce7;"></div>',
    "</div></div>",
    '<script src="https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@1.3.1/dist/tf.min.js"></script>',
    '<script src="https://cdn.jsdelivr.net/npm/@teachablemachine/image@0.8.3/dist/teachablemachine-image.min.js"></script>',
    "<script>",
    f'const TM_MODEL_URL = "{model_url}";',
    "let tmModel, tmWebcam, tmLabels, tmCount;",
    "function pickColor(rawName) {",
    "  const s = String(rawName || '').toLowerCase();",
    "  if (s.includes('e-waste') || s.includes('ewaste') || s.includes('e waste') || s.includes('electronic') ||
