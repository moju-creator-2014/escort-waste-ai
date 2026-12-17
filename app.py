import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(
    page_title="EcoSort AI — Dry, Wet & E-Waste Identifier",
    page_icon="♻️",
    layout="wide",
)

# Replace this default URL anytime if you train a new Teachable Machine model
DEFAULT_TM_URL = "https://teachablemachine.withgoogle.com/models/XXXXX/"

st.title("♻️ EcoSort AI — Dry, Wet & E-Waste Identifier")
st.caption("Dry Waste (Blue Bin) • Wet Waste (Green Bin) • E-Waste (Special Drop-Off)")

c1, c2, c3 = st.columns(3)
with c1:
    st.info("**Dry Waste → Blue Bin**\n\nPlastic, paper, cardboard, metal & glass")
with c2:
    st.success("**Wet Waste → Green Bin**\n\nFood scraps, peels, tea leaves & leaves")
with c3:
    st.warning("**E-Waste → Special Drop-Off**\n\nPhones, cables, batteries & electronics")

with st.expander("Optional: Change Model URL"):
    custom_url = st.text_input(
        "Teachable Machine shareable model URL",
        value=DEFAULT_TM_URL,
        placeholder="https://teachablemachine.withgoogle.com/models/XXXXX/",
    )

clean_url = (custom_url or DEFAULT_TM_URL).strip()
if not clean_url.endswith("/"):
    clean_url = clean_url + "/"

html_code = (
    '<div style="font-family:Inter,system-ui,-apple-system,sans-serif;padding:18px;border:1px solid #bbf7d0;border-radius:14px;background:#f0fdf4;color:#0f172a;">'
    '<button id="startBtn" onclick="init()" style="padding:10px 18px;border:0;border-radius:9px;background:#15803d;color:#ffffff;font-weight:700;font-size:14px;cursor:pointer;">'
    "Start Webcam"
    "</button>"
    '<div id="statusMsg" style="margin-top:10px;font-weight:600;color:#166534;"></div>'
    '<div style="display:flex;gap:22px;flex-wrap:wrap;margin-top:14px;align-items:flex-start;">'
    '<div id="webcam-container" style="border-radius:12px;overflow:hidden;border:2px solid #86efac;background:#ffffff;"></div>'
    '<div id="label-container" style="flex:1;min-width:250px;background:#ffffff;padding:14px 16px;border-radius:12px;border:1px solid #dcfce7;font-size:16px;line-height:1.9;"></div>'
    "</div>"
    "</div>"
    '<script src="https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@1.3.1/dist/tf.min.js"></script>'
    '<script src="https://cdn.jsdelivr.net/npm/@teachablemachine/image@0.8.3/dist/teachablemachine-image.min.js"></script>'
    "<script>"
    f'const URL = "{clean_url}";'
    "let model, webcam, labelContainer, maxPredictions;"
    "function styleForClass(name) {"
    "  const l = name.toLowerCase();"
    '  if (l.includes("e-waste") || l.includes("ewaste") || l.includes("e waste") || l.includes("electronic") || l.includes("battery") || l.includes("cable"))'
    '    return { color: "#4338ca", bar: "#4f46e5" };'
    '  if (l.includes("wet") || l.includes("organic") || l.includes("food") || l.includes("compost") || l.includes("peel"))'
    '    return { color: "#15803d", bar: "#16a34a" };'
    '  if (l.includes("dry") || l.includes("plastic") || l.includes("paper") || l.includes("cardboard") || l.includes("metal") || l.includes("glass"))'
    '    return { color: "#0369a1", bar: "#0284c7" };'
    '  return { color: "#475569", bar: "#64748b" };'
    "}"
    "async function init() {"
    '  document.getElementById("startBtn").innerText = "Loading model...";'
    '  document.getElementById("statusMsg").innerText = "Connecting to Teachable Machine model...";'
    "  try {"
    '    model = await tmImage.load(URL + "model.json", URL + "metadata.json");'
    "    maxPredictions = model.getTotalClasses();"
    "    webcam = new tmImage.Webcam(280, 280, true);"
    "    await webcam.setup();"
    "    await webcam.play();"
    "    window.requestAnimationFrame(loop);"
    '    document.getElementById("webcam-container").innerHTML = "";'
    '    document.getElementById("webcam-container").appendChild(webcam.canvas);'
    "    labelContainer = document.getElementById('label-container');"
    '    labelContainer.innerHTML = "";'
    "    for (let i = 0; i < maxPredictions; i++) {"
    '      labelContainer.appendChild(document.createElement("div"));'
    "    }"
    '    document.getElementById("startBtn").style.display = "none";'
    '    document.getElementById("statusMsg").innerText = "Live scanner active";'
    "  } catch (e) {"
    '    document.getElementById("startBtn").innerText = "Start Webcam";'
    '    document.getElementById("statusMsg").innerHTML = "<span style=\\"color:#b91c1c;font-weight:700;\\">Could not load model URL. Open Optional: Change Model URL above and paste your valid Teachable Machine link.</span>";'
    "  }"
    "}"
    "async function loop() {"
    "  webcam.update();"
    "  const prediction = await model.predict(webcam.canvas);"
    "  for (let i = 0; i < maxPredictions; i++) {"
    "    const p = prediction[i];"
    "    const pct = (p.probability * 100).toFixed(1);"
    "    const stStyle = styleForClass(p.className);"
    "    labelContainer.childNodes[i].innerHTML ="
    '      "<div style=\\"margin-bottom:8px;\\">" +'
    '      "<span style=\\"color:" + stStyle.color + ";font-weight:800;font-size:16px;\\">" + p.className + ": " + pct + "%</span>" +'
    '      "<div style=\\"height:9px;background:#e2e8f0;border-radius:999px;overflow:hidden;margin-top:3px;\\">" +'
    '      "<div style=\\"height:100%;width:" + pct + "%;background:" + stStyle.bar + ";\\"></div>" +'
    '      "</div></div>";'
    "  }"
    "  window.requestAnimationFrame(loop);"
    "}"
    "</script>"
)

components.html(html_code, height=430)
