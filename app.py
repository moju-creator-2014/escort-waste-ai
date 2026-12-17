import os
import datetime
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageOps
import numpy as np

st.set_page_config(
    page_title="EcoSort AI — Smart Waste Identifier",
    page_icon="♻️",
    layout="wide",
)

WASTE_GUIDE = {
    "E-Waste": {
        "bin": "Special E-Waste Drop-Off (Do NOT bin)",
        "color": "#4f46e5",
        "advice": "Back up and wipe personal data, then take old phones, cables, PCBs, or batteries to an authorized e-waste collection point.",
        "tip": "Circuit boards contain recoverable metals plus lead/lithium that pollute soil if landfilled.",
        "recyclable": False,
    },
    "Plastic": {
        "bin": "Blue Bin — Dry Recyclables",
        "color": "#0284c7",
        "advice": "Empty, rinse lightly, air-dry, and crush bottles flat before dropping into dry recyclables.",
        "tip": "Removing food residue prevents entire recycling batches from being rejected.",
        "recyclable": True,
    },
    "Organic": {
        "bin": "Green Bin — Wet / Compost",
        "color": "#15803d",
        "advice": "Place fruit/vegetable peels, tea leaves, and food scraps into the wet-waste or compost bin.",
        "tip": "Keep plastic bags and stickers out of organic waste.",
        "recyclable": True,
    },
    "Paper": {
        "bin": "Blue / Yellow — Paper Recycling",
        "color": "#b45309",
        "advice": "Flatten cardboard boxes and keep paper sheets clean and dry.",
        "tip": "Grease-soaked paper cannot be pulped—compost oily pieces instead.",
        "recyclable": True,
    },
    "Glass": {
        "bin": "Teal / Glass Recycling Crate",
        "color": "#0f766e",
        "advice": "Rinse jars and bottles, remove metal lids, and wrap broken glass safely.",
        "tip": "Glass can be recycled endlessly without losing quality.",
        "recyclable": True,
    },
    "Metal": {
        "bin": "Metal / Dry Recyclables Bin",
        "color": "#475569",
        "advice": "Rinse cans and tins, fold sharp lids inward, and drop into dry/metal recycling.",
        "tip": "Recycling aluminum cans saves about 95% of the energy needed to make new cans.",
        "recyclable": True,
    },
}

def match_guide(label: str):
    low = label.lower()
    for name, info in WASTE_GUIDE.items():
        if name.lower() in low or (name == "E-Waste" and any(k in low for k in ["ewaste", "electronic", "battery", "cable", "phone", "pcb"])):
            return name, info
    return label, {
        "bin": "Check local municipal waste guidelines",
        "color": "#0f7651",
        "advice": "Verify whether this item belongs in dry recyclables, wet compost, or hazardous drop-off.",
        "tip": "Always keep dry recyclables clean and separate from wet waste.",
        "recyclable": False,
    }

@st.cache_resource
def load_local_keras_model(model_path: str, labels_path: str):
    from keras.models import load_model
    model = load_model(model_path, compile=False)
    with open(labels_path, "r", encoding="utf-8") as f:
        labels = [line.strip() for line in f.readlines() if line.strip()]
    return model, labels

if "history" not in st.session_state:
    st.session_state.history = []

st.title("♻️ EcoSort AI — Smart Waste Identifier")
st.caption("Powered by Python (Streamlit), Google Teachable Machine & MIT RAISE Playground")

tab_python, tab_tm_web, tab_mit = st.tabs([
    "🐍 Python AI Scanner (Keras)",
    "🌐 Live Teachable Machine URL",
    "🧩 MIT RAISE Playground Guide",
])

# ==================== TAB 1: PYTHON KERAS SCANNER ====================
with tab_python:
    left, right = st.columns([1.05, 1])

    with left:
        st.subheader("1. Model Files")
        model_exists = os.path.exists("keras_model.h5") and os.path.exists("labels.txt")
        if model_exists:
            st.success("Detected local `keras_model.h5` and `labels.txt`!")
        else:
            st.info(
                "Place `keras_model.h5` and `labels.txt` (from Teachable Machine → Export → TensorFlow → Keras) "
                "in this folder to run real Python predictions."
            )

        input_mode = st.radio("Choose input source", ["Upload Photo", "Use Webcam"], horizontal=True)
        uploaded_img = None
        if input_mode == "Upload Photo":
            f = st.file_uploader("Upload a waste image", type=["jpg", "jpeg", "png", "webp"])
            if f:
                uploaded_img = Image.open(f).convert("RGB")
        else:
            cam = st.camera_input("Take a photo of the waste item")
            if cam:
                uploaded_img = Image.open(cam).convert("RGB")

        if uploaded_img:
            st.image(uploaded_img, caption="Captured / Uploaded Item", use_container_width=True)

    with right:
        st.subheader("2. Identification Result")
        if not uploaded_img:
            st.markdown("Upload or capture a waste photo on the left to classify it.")
        elif not model_exists:
            st.warning(
                "Your local Teachable Machine Keras model isn't added yet. "
                "Switch to the **Live Teachable Machine URL** tab to test immediately with a shareable link!"
            )
        else:
            try:
                model, class_names = load_local_keras_model("keras_model.h5", "labels.txt")
                img_fit = ImageOps.fit(uploaded_img, (224, 224), Image.Resampling.LANCZOS)
                data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)
                data[0] = (np.asarray(img_fit).astype(np.float32) / 127.5) - 1

                preds = model.predict(data)[0]
                ranked = sorted(
                    [(class_names[i].split(" ", 1)[-1], float(preds[i])) for i in range(len(preds))],
                    key=lambda x: x[1],
                    reverse=True,
                )
                top_label, top_prob = ranked[0]
                cat_name, info = match_guide(top_label)

                st.success(f"**Detected:** {cat_name}  ({top_prob * 100:.1f}% confidence)")
                st.markdown(f"**Recommended Bin:** `{info['bin']}`")
                st.write(info["advice"])
                st.info(f"Tip: {info['tip']}")

                st.markdown("**Confidence Breakdown**")
                for lbl, prob in ranked[:6]:
                    st.progress(min(max(prob, 0.0), 1.0), text=f"{lbl} — {prob * 100:.1f}%")

                st.session_state.history.insert(0, {
                    "Time": datetime.datetime.now().strftime("%H:%M:%S"),
                    "Item": cat_name,
                    "Confidence": f"{top_prob * 100:.1f}%",
                    "Bin": info["bin"],
                })
                st.session_state.history = st.session_state.history[:15]
            except Exception as exc:
                st.error(f"Could not run Keras prediction: {exc}")

    if st.session_state.history:
        st.divider()
        st.subheader("Session Scan History")
        st.dataframe(st.session_state.history, use_container_width=True, hide_index=True)

# ==================== TAB 2: LIVE TEACHABLE MACHINE URL ====================
with tab_tm_web:
    st.subheader("Run Any Teachable Machine Model Link Right Inside This Python Website")
    tm_url = st.text_input(
        "Teachable Machine Shareable Model URL",
        placeholder="https://teachablemachine.withgoogle.com/models/XXXXX/",
    )
    if tm_url.strip():
        clean_url = tm_url.strip()
        if not clean_url.endswith("/"):
            clean_url += "/"
        embedded_html = f"""
        <div style="font-family:Inter,system-ui,sans-serif;padding:16px;border:1px solid #d1e7dd;border-radius:14px;background:#f8fbf9;">
          <button id="startBtn" onclick="init()" style="background:#0f7651;color:#fff;border:0;padding:10px 18px;border-radius:10px;font-weight:600;cursor:pointer;">
            Start Live Webcam Classifier
          </button>
          <div style="display:flex;gap:20px;flex-wrap:wrap;margin-top:16px;align-items:flex-start;">
            <div id="webcam-container" style="border-radius:12px;overflow:hidden;"></div>
            <div id="label-container" style="flex:1;min-width:220px;font-size:15px;line-height:1.8;"></div>
          </div>
        </div>
        <script src="https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@1.3.1/dist/tf.min.js"></script>
        <script src="https://cdn.jsdelivr.net/npm/@teachablemachine/image@0.8.3/dist/teachablemachine-image.min.js"></script>
        <script>
          const URL = "{clean_url}";
          let model, webcam, labelContainer, maxPredictions;
          async function init() {{
            document.getElementById("startBtn").textContent = "Loading model...";
            model = await tmImage.load(URL + "model.json", URL + "metadata.json");
            maxPredictions = model.getTotalClasses();
            webcam = new tmImage.Webcam(280, 280, true);
            await webcam.setup();
            await webcam.play();
            window.requestAnimationFrame(loop);
            document.getElementById("webcam-container").innerHTML = "";
            document.getElementById("webcam-container").appendChild(webcam.canvas);
            labelContainer = document.getElementById("label-container");
            labelContainer.innerHTML = "";
            for (let i = 0; i < maxPredictions; i++) {{
              labelContainer.appendChild(document.createElement("div"));
            }}
            document.getElementById("startBtn").style.display = "none";
          }}
          async function loop() {{
            webcam.update();
            const prediction = await model.predict(webcam.canvas);
            prediction.sort((a, b) => b.probability - a.probability);
            for (let i = 0; i < maxPredictions; i++) {{
              const pct = (prediction[i].probability * 100).toFixed(1);
              labelContainer.childNodes[i].innerHTML =
                `<div style="margin-bottom:8px;"><strong>${{prediction[i].className}}</strong>: ${{pct}}%
                 <div style="height:8px;background:#e2e8f0;border-radius:99px;overflow:hidden;">
                   <div style="height:100%;width:${{pct}}%;background:#0f7651;"></div>
                 </div></div>`;
            }}
            window.requestAnimationFrame(loop);
          }}
        </script>
        """
        components.html(embedded_html, height=390)
    else:
        st.markdown(
            "1. Open [Teachable Machine](https://teachablemachine.withgoogle.com/train/image)\n"
            "2. Train classes: `E-Waste`, `Plastic`, `Organic`, `Paper`, `Glass`, `Metal`\n"
            "3. Click **Export Model → Upload my model → Copy link** and paste it above."
        )

# ==================== TAB 3: MIT RAISE PLAYGROUND ====================
with tab_mit:
    st.subheader("Connect the Exact Same Model to MIT RAISE Playground")
    st.markdown(
        """
        1. Open **[MIT RAISE Playground](https://playground.raise.mit.edu/)** in your browser.
        2. Start a new project and add the **Image Classification / Teachable Machine** extension.
        3. Paste your **Teachable Machine shareable URL** (same link used in Tab 2).
        4. Build these simple blocks:
           - `when green flag clicked` → turn video on & load model URL
           - `when image classified` → check predicted class:
             - if `E-Waste` → say `"Take to E-Waste drop-off! Do not bin."`
             - if `Plastic` → say `"Blue Bin — Dry Recyclables"`
             - if `Organic` → say `"Green Bin — Compost"`
             - if `Paper` → say `"Paper Recycling Bin"`
             - if `Glass` → say `"Glass Recycling Crate"`
             - if `Metal` → say `"Metal Recycling Bin"`
        """
    )
