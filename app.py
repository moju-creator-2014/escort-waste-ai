import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(
    page_title="EcoSort AI — Dry, Wet & E-Waste Identifier",
    page_icon="♻️",
    layout="wide",
)

DEFAULT_TM_URL = "https://teachablemachine.withgoogle.com/models/vshAjIaE_/"

st.title("♻️ EcoSort AI — Dry, Wet & E-Waste Identifier")
st.caption("Dry Waste (Blue Bin) • Wet Waste (Green Bin) • E-Waste (Special Drop-Off)")

c1, c2, c3 = st.columns(3)
with c1:
    st.info("**Dry Waste → Blue Bin**\n\nPlastic, paper, cardboard, metal & glass")
with c2:
    st.success("**Wet Waste → Green Bin**\n\nFood scraps, peels, tea leaves & leaves")
with c3:
    st.warning("**E-Waste → Special Drop-Off**\n\nPhones, cables, batteries & electronics")

model_url = DEFAULT_TM_URL.strip()
if not model_url.endswith("/"):
    model_url = model_url + "/"

html_code = """
<div style="font-family:sans-serif;padding:18px;border:1px solid #bbf7d0;border-radius:14px;background:#f0fdf4;color:#0f172a;">
  <button id="startBtn" onclick="init()" style="padding:11px 20px;border:0;border-radius:9px;background:#15803d;color:#ffffff;font-weight:700;font-size:15px;cursor:pointer;">
    Start Webcam
  </button>
  <div id="statusMsg" style="margin-top:10px;font-weight:700;color:#166534;">
    Ready — tap Start Webcam to scan waste
  </div>
  <div id="topResult" style="display:none;margin-top:12px;padding:12px 16px;border-radius:10px;border:2px solid #86efac;background:#ffffff;font-size:20px;font-weight:800;"></div>
  <div style="display:flex;gap:22px;flex-wrap:wrap;margin-top:14px;align-items:flex-start;">
    <div id="webcam-container" style="border-radius:12px;overflow:hidden;border:2px solid #86efac;background:#ffffff;"></div>
    <div id="label-container" style="flex:1;min-width:250px;background:#ffffff;padding:14px 16px;border-radius:12px;border:1px solid #dcfce7;"></div>
  </div>
</div>
<script src="https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@1.3.1/dist/tf.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/@teachablemachine/image@0.8.3/dist/teachablemachine-image.min.js"></script>
<script>
  const MODEL_URL = "__MODEL_URL__";
  let model, webcam, labelContainer, maxPredictions;

  function getColors(name) {
    const s = String(name || "").toLowerCase();
    if (s.includes("e-waste") || s.includes("ewaste") || s.includes("electronic") || s.includes("battery") || s.includes("cable")) {
      return ["#4338ca", "#4f46e5"];
    }
    if (s.includes("wet") || s.includes("organic") || s.includes("food") || s.includes("compost") || s.includes("peel")) {
      return ["#15803d", "#16a34a"];
    }
    if (s.includes("dry") || s.includes("plastic") || s.includes("paper") || s.includes("cardboard") || s.includes("metal") || s.includes("glass")) {
      return ["#0369a1", "#0284c7"];
    }
    return ["#475569", "#64748b"];
  }

  function getBinTip(name) {
    const s = String(name || "").toLowerCase();
    if (s.includes("e-waste") || s.includes("ewaste") || s.includes("electronic") || s.includes("battery") || s.includes("cable")) {
      return " → Special Drop-Off";
    }
    if (s.includes("wet") || s.includes("organic") || s.includes("food") || s.includes("compost") || s.includes("peel")) {
      return " → Green Bin";
    }
    if (s.includes("dry") || s.includes("plastic") || s.includes("paper") || s.includes("cardboard") || s.includes("metal") || s.includes("glass")) {
      return " → Blue Bin";
    }
    return "";
  }

  async function init() {
    const btn = document.getElementById("startBtn");
    const msg = document.getElementById("statusMsg");
    btn.innerText = "Loading scanner...";
    msg.innerText = "Loading AI model and camera...";
    try {
      model = await tmImage.load(MODEL_URL + "model.json", MODEL_URL + "metadata.json");
      maxPredictions = model.getTotalClasses();
      webcam = new tmImage.Webcam(280, 280, true);
      await webcam.setup();
      await webcam.play();
      document.getElementById("webcam-container").innerHTML = "";
      document.getElementById("webcam-container").appendChild(webcam.canvas);
      labelContainer = document.getElementById("label-container");
      labelContainer.innerHTML = "";
      for (let i = 0; i < maxPredictions; i++) {
        const row = document.createElement("div");
        row.style.marginBottom = "10px";
        const labelEl = document.createElement("div");
        labelEl.style.fontWeight = "800";
        labelEl.style.fontSize = "16px";
        const barTrack = document.createElement("div");
        barTrack.style.height = "10px";
        barTrack.style.background = "#e2e8f0";
        barTrack.style.borderRadius = "999px";
        barTrack.style.overflow = "hidden";
        barTrack.style.marginTop = "4px";
        const barFill = document.createElement("div");
        barFill.style.height = "100%";
        barFill.style.width = "0%";
        barTrack.appendChild(barFill);
        row.appendChild(labelEl);
        row.appendChild(barTrack);
        labelContainer.appendChild(row);
      }
      btn.style.display = "none";
      msg.innerText = "Scanner live — show a waste item to the camera";
      window.requestAnimationFrame(loop);
    } catch (err) {
      btn.innerText = "Start Webcam";
      msg.innerText = "Could not start camera or load model. Check camera permission
      """.replace("__MODEL_URL__", model_url)

components.html(html_code, height=500)
