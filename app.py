import datetime
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(
    page_title="EcoSort AI — Dry, Wet & E-Waste Identifier",
    page_icon="♻️",
    layout="wide",
)

if "history" not in st.session_state:
    st.session_state.history = []

st.title("♻️ EcoSort AI — Dry, Wet & E-Waste Identifier")
st.caption("Dry Waste (Blue Bin) • Wet Waste (Green Bin) • E-Waste (Special Drop-Off)")

c1, c2, c3 = st.columns(3)
with c1:
    st.info("**Dry Waste → Blue Bin**\n\nPlastic, paper, cardboard, metal & glass")
with c2:
    st.success("**Wet Waste → Green Bin**\n\nFood scraps, peels, tea leaves & leaves")
with c3:
    st.warning("**E-Waste → Special Drop-Off**\n\nPhones, cables, batteries & electronics")

st.subheader("Live Teachable Machine Scanner")
tm_url = st.text_input(
    "Paste your Teachable Machine shareable model URL",
    placeholder="https://teachablemachine.withgoogle.com/models/XXXXX/",
)

if tm_url.strip():
    clean_url = tm_url.strip()
    if not clean_url.endswith("/"):
        clean_url = clean_url + "/"

    html_code = (
        '<div style="font-family:sans-serif;padding:16px;border:1px solid #d1e7dd;border-radius:12px;">'
        '<button id="startBtn" onclick="init()" style="padding:10px 18px;border:0;border-radius:8px;background:#0f7651;color:#fff;font-weight:600;cursor:pointer;">'
        "Start Webcam"
        "</button>"
        '<div style="display:flex;gap:20px;flex-wrap:wrap;margin-top:16px;">'
        '<div id="webcam-container"></div>'
        '<div id="label-container" style="font-size:15px;line-height:1.8;"></div>'
        "</div>"
        "</div>"
        '<script src="https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@1.3.1/dist/tf.min.js"></script>'
        '<script src="https://cdn.jsdelivr.net/npm/@teachablemachine/image@0.8.3/dist/teachablemachine-image.min.js"></script>'
        "<script>"
        f'const URL = "{clean_url}";'
        "let model, webcam, labelContainer, maxPredictions;"
        "async function init() {"
        '  document.getElementById("startBtn").innerText = "Loading...";'
        '  model = await tmImage.load(URL + "model.json", URL + "metadata.json");'
        "  maxPredictions = model.getTotalClasses();"
        "  webcam = new tmImage.Webcam(280, 280, true);"
        "  await webcam.setup();"
        "  await webcam.play();"
        "  window.requestAnimationFrame(loop);"
        '  document.getElementById("webcam-container").innerHTML = "";'
        '  document.getElementById("webcam-container").appendChild(webcam.canvas);'
        '  labelContainer = document.getElementById("label-container");'
        '  labelContainer.innerHTML = "";'
        "  for (let i = 0; i < maxPredictions; i++) {"
        '    labelContainer.appendChild(document.createElement("div"));'
        "  }"
        '  document.getElementById("startBtn").style.display = "none";'
        "}"
        "async function loop() {"
        "  webcam.update();"
        "  const prediction = await model.predict(webcam.canvas);"
        "  for (let i = 0; i < maxPredictions; i++) {"
        "    const p = prediction[i];"
        '    labelContainer.childNodes[i].innerHTML = p.className + ": " + (p.probability * 100).toFixed(1) + "%";'
        "  }"
        "  window.requestAnimationFrame(loop);"
        "}"
        "</script>"
    )

    components.html(html_code, height=380)
else:
    st.markdown(
        "1. Open Teachable Machine and train your classes.\n"
        "2. Click **Export Model → Upload my model → Copy link**.\n"
        "3. Paste the link above and click **Start Webcam**."
    )
