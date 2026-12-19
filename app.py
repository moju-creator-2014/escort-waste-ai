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
  <div style="display:flex;gap:10px;flex-wrap:wrap;align-items:center;">
    <button id="startBtn" onclick="init()" style="padding:11px 20px;border:0;border-radius:9px;background:#15803d;color:#ffffff;font-weight:700;font-size:15px;cursor:pointer;">
      Start Webcam
    </button>
    <label for="uploadInput" style="padding:11px 18px;border-radius:9px;background:#ffffff;color:#0f172a;border:2px solid #15803d;font-weight:700;font-size:15px;cursor:pointer;">
      Upload Image
    </label>
    <input id="uploadInput" type="file" accept="image/*" onchange="handleImageUpload(event)" style="display:none;" />
    <button id="stopBtn" onclick="stopWebcam()" style="display:none;padding:11px 16px;border:0;border-radius:9px;background:#334155;color:#ffffff;font-weight:700;font-size:14px;cursor:pointer;">
      Stop Webcam
    </button>
  </div>
  <div id="statusMsg" style="margin-top:10px;font-weight:700;color:#166534;">
    Ready — tap Start Webcam or Upload Image to scan waste
  </div>
  <div style="display:flex;gap:22px;flex-wrap:wrap;margin-top:14px;align-items:flex-start;">
    <div id="webcam-container" style="width:280px;min-height:280px;display:flex;align-items:center;justify-content:center;border-radius:12px;overflow:hidden;border:2px solid #86efac;background:#ffffff;color:#64748b;font-size:14px;">
      No image or camera active
    </div>
    <div id="label-container" style="flex:1;min-width:250px;background:#ffffff;padding:14px 16px;border-radius:12px;border:1px solid #dcfce7;"></div>
  </div>
</div>
<script src="https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@1.3.1/dist/tf.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/@teachablemachine/image@0.8.3/dist/teachablemachine-image.min.js"></script>
<script>
  const MODEL_URL = "__MODEL_URL__";
  let model, webcam, labelContainer, maxPredictions;
  let isWebcamRunning = false;
  let rafId = null;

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

  function buildBars(count) {
    labelContainer = document.getElementById("label-container");
    labelContainer.innerHTML = "";
    for (let i = 0; i < count; i++) {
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
  }

  async function ensureModelLoaded() {
    if (!model) {
      model = await tmImage.load(MODEL_URL + "model.json", MODEL_URL + "metadata.json");
      maxPredictions = model.getTotalClasses();
      buildBars(maxPredictions);
    }
  }

  async function renderPredictions(source) {
    const predictions = await model.predict(source);
    for (let i = 0; i < maxPredictions; i++) {
      const p = predictions[i];
      const pct = (p.probability * 100).toFixed(1);
      const [textCol, fillCol] = getColors(p.className);
      const row = labelContainer.childNodes[i];
      const labelEl = row.childNodes[0];
      const barFill = row.childNodes[1].childNodes[0];
      labelEl.innerText = p.className + ": " + pct + "%";
      labelEl.style.color = textCol;
      barFill.style.width = pct + "%";
      barFill.style.background = fillCol;
    }
  }

  async function init() {
    const btn = document.getElementById("startBtn");
    const stopBtn = document.getElementById("stopBtn");
    const msg = document.getElementById("statusMsg");
    btn.innerText = "Loading scanner...";
    msg.style.color = "#166534";
    msg.innerText = "Loading AI model and camera...";
    try {
      await ensureModelLoaded();
      if (webcam) {
        await webcam.stop();
      }
      webcam = new tmImage.Webcam(280, 280, true);
      await webcam.setup();
      await webcam.play();
      const camBox = document.getElementById("webcam-container");
      camBox.innerHTML = "";
      camBox.appendChild(webcam.canvas);
      isWebcamRunning = true;
      btn.style.display = "none";
      stopBtn.style.display = "inline-block";
      msg.innerText = "Scanner live — show a waste item to the camera";
      rafId = window.requestAnimationFrame(loop);
    } catch (err) {
      btn.style.display = "inline-block";
      btn.innerText = "Start Webcam";
      msg.innerText = "Could not start camera or load model. Check camera permission and model URL.";
      msg.style.color = "#b91c1c";
    }
  }

  async function stopWebcam() {
    isWebcamRunning = false;
    if (rafId) {
      window.cancelAnimationFrame(rafId);
      rafId = null;
    }
    if (webcam) {
      await webcam.stop();
    }
    document.getElementById("stopBtn").style.display = "none";
    const startBtn = document.getElementById("startBtn");
    startBtn.style.display = "inline-block";
    startBtn.innerText = "Start Webcam";
    document.getElementById("statusMsg").innerText = "Webcam stopped — you can still upload an image";
  }

  async function handleImageUpload(event) {
    const file = event.target.files && event.target.files[0];
    if (!file) return;
    const msg = document.getElementById("statusMsg");
    msg.style.color = "#166534";
    msg.innerText = "Loading model and analyzing uploaded image...";

    try {
      await stopWebcam();
      await ensureModelLoaded();

      const reader = new FileReader();
      reader.onload = function(e) {
        const img = new Image();
        img.onload = async function() {
          const previewCanvas = document.createElement("canvas");
          previewCanvas.width = 280;
          previewCanvas.height = 280;
          const ctx = previewCanvas.getContext("2d");
          ctx.fillStyle = "#ffffff";
          ctx.fillRect(0, 0, 280, 280);
          const scale = Math.min(280 / img.width, 280 / img.height);
          const drawW = img.width * scale;
          const drawH = img.height * scale;
          const offsetX = (280 - drawW) / 2;
          const offsetY = (280 - drawH) / 2;
          ctx.drawImage(img, offsetX, offsetY, drawW, drawH);

          const camBox = document.getElementById("webcam-container");
          camBox.innerHTML = "";
          camBox.appendChild(previewCanvas);

          await renderPredictions(previewCanvas);
          msg.innerText = "Uploaded image classified: " + file.name;
        };
        img.src = e.target.result;
      };
      reader.readAsDataURL(file);
    } catch (err) {
      msg.innerText = "Could not classify uploaded image. Check model URL and try another file.";
      msg.style.color = "#b91c1c";
    }
    event.target.value = "";
  }

  async function loop() {
    if (!isWebcamRunning) return;
    webcam.update();
    await renderPredictions(webcam.canvas);
    rafId = window.requestAnimationFrame(loop);
  }
</script>
""".replace("__MODEL_URL__", model_url)

components.html(html_code, height=460)
