import os
import datetime
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageOps
import numpy as np

st.set_page_config(
    page_title="EcoSort AI — Dry, Wet & E-Waste Identifier",
    page_icon="♻️",
    layout="wide",
)

WASTE_GUIDE = {
    "Dry Waste": {
        "bin": "Blue Bin — Dry Recyclables",
        "color": "#0284c7",
        "examples": "Plastic bottles, paper, cardboard, metal cans, glass jars, clean wrappers",
        "advice": "Keep it clean and dry. Rinse bottles or cans lightly, flatten cardboard, and drop into the Blue dry-waste bin.",
        "tip": "Mixing food scraps or liquids into dry waste ruins recycling for the entire batch.",
    },
    "Wet Waste": {
        "bin": "Green Bin — Wet / Compostable Waste",
        "color": "#15803d",
        "examples": "Fruit & vegetable peels, leftover food, tea leaves, coffee grounds, flowers, leaves",
        "advice": "Place directly into the Green wet-waste bin or home compost pit so it can break down naturally into compost.",
        "tip": "Never wrap wet waste inside a plastic bag—keep it separate so it can be composted properly.",
    },
    "E-Waste": {
        "bin": "Special E-Waste Collection Point (Do NOT bin)",
        "color": "#4f46e5",
        "examples": "Old phones, chargers, USB cables, batteries, circuit boards, earphones, LED bulbs",
        "advice": "Do not throw in regular blue or green bins. Wipe personal data if applicable and hand it over to an authorized e-waste drop-off point.",
        "tip": "Electronics contain recoverable metals like copper and gold—plus lithium and lead that can pollute soil if landfilled.",
    },
}


def match_guide(label: str):
    low = label.lower()
    if any(k in low for k in ["no waste", "nothing", "background", "none", "empty", "human", "person"]):
        return "No Waste Detected", {
            "bin": "No Bin Needed",
            "color": "#64748b",
            "examples": "Empty room, desk, or person without waste",
            "advice": "Hold a waste item clearly in front of the camera to identify its bin.",
            "tip": "Good lighting and holding the item steady improves accuracy.",
        }
    if any(k in low for k in ["e-waste", "ewaste", "e waste", "electronic", "battery", "cable", "phone", "charger", "pcb", "circuit"]):
        return "E-Waste", WASTE_GUIDE["E-Waste"]
    if any(k in low for k in ["wet", "organic", "food", "compost", "peel", "banana", "vegetable", "fruit", "bio"]):
        return "Wet Waste", WASTE_GUIDE["Wet Waste"]
    if any(k in low for k in ["dry", "plastic", "paper", "cardboard", "metal", "glass", "bottle", "can", "wrapper"]):
        return "Dry Waste", WASTE_GUIDE["Dry Waste"]
    return label, {
        "bin": "Check your Teachable Machine class name",
        "color": "#0f7651",
        "examples": "Name your classes: Dry Waste, Wet Waste, E-Waste",
        "advice": "Match your class label to Dry Waste, Wet Waste, or E-Waste for automatic bin guidance.",
        "tip": "Train 30–50 photos per class in good lighting for the best accuracy.",
    }


def _load_h5_datasets(h5_path: str):
    import h5py

    datasets = []

    def visitor(name, obj):
        if isinstance(obj, h5py.Dataset):
            datasets.append((name, np.array(obj)))

    with h5py.File(h5_path, "r") as f:
        root = f["model_weights"] if "model_weights" in f else f
        root.visititems(visitor)
    return datasets


def _assign_weights_carefully(model, h5_path: str):
    datasets = _load_h5_datasets(h5_path)
    stats = {
        "h5_datasets": len(datasets),
        "layers_matched": 0,
        "layers_total": 0,
        "load_error": "",
    }
    if not datasets:
        stats["load_error"] = "No datasets found inside keras_model.h5"
        return stats

    # Group datasets by immediate parent group
    groups = {}
    for full_name, arr in datasets:
        parent = full_name.rsplit("/", 1)[0] if "/" in full_name else full_name
        groups.setdefault(parent, []).append((full_name, arr))

    used_groups = set()
    used_flat = set()

    def walk_leaf(layer):
        sublayers = getattr(layer, "layers", None)
        if sublayers:
            for sub in sublayers:
                walk_leaf(sub)
            return

        w = layer.get_weights()
        if not w:
            return
        stats["layers_total"] += 1
        shapes = [x.shape for x in w]

        # Pass 1: Match full weight tuple by shape within an unused group
        for g_key, g_items in groups.items():
            if g_key in used_groups:
                continue
            g_shapes = [item[1].shape for item in g_items]
            if g_shapes == shapes:
                try:
                    layer.set_weights([item[1].astype(t.dtype) for item, t in zip(g_items, w)])
                    used_groups.add(g_key)
                    stats["layers_matched"] += 1
                    return
                except Exception:
                    pass

        # Pass 2: Match individual weight tensors by shape
        matched = []
        any_hit = False
        for target in w:
            chosen_idx = None
            for idx, (_, arr) in enumerate(datasets):
                if idx in used_flat:
                    continue
                if arr.shape == target.shape:
                    chosen_idx = idx
                    break
            if chosen_idx is not None:
                used_flat.add(chosen_idx)
                matched.append(datasets[chosen_idx][1].astype(target.dtype))
                any_hit = True
            else:
                matched.append(target)

        if any_hit:
            try:
                layer.set_weights(matched)
                stats["layers_matched"] += 1
            except Exception as exc:
                stats["load_error"] = str(exc)

    walk_leaf(model)
    return stats


@st.cache_resource
def load_local_keras_model(model_path: str, labels_path: str):
    import tensorflow as tf
    from keras.layers import DepthwiseConv2D, Dense, Dropout, GlobalAveragePooling2D

    with open(labels_path, "r", encoding="utf-8") as f:
        labels = [line.strip() for line in f.readlines() if line.strip()]
    num_classes = len(labels) or 4

    class CompatDepthwiseConv2D(DepthwiseConv2D):
        def __init__(self, *args, **kwargs):
            kwargs.pop("groups", None)
            super().__init__(*args, **kwargs)

    custom_objects = {"DepthwiseConv2D": CompatDepthwiseConv2D}
    info = {"mode": "standard", "layers_matched": 0, "layers_total": 0, "error": ""}

    try:
        model = tf.keras.models.load_model(
            model_path,
            compile=False,
            custom_objects=custom_objects,
            safe_mode=False,
        )
        test_out = model(np.zeros((1, 224, 224, 3), dtype=np.float32), training=False)
        test_arr = np.asarray(
            next(iter(test_out.values())) if isinstance(test_out, dict) else (test_out[0] if isinstance(test_out, (list, tuple)) else test_out)
        )
        if np.isfinite(test_arr).all():
            return model, labels, info
    except Exception as exc:
        info["error"] = str(exc)

    # Fallback: Rebuild MobileNetV2 classifier head matching Teachable Machine structure
    base = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights=None,
    )
    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = base(inputs, training=False)
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.2)(x)
    x = Dense(100, activation="relu")(x)
    outputs = Dense(num_classes, activation="softmax")(x)
    rebuilt = tf.keras.Model(inputs, outputs)

    w_stats = _assign_weights_carefully(rebuilt, model_path)
    info["mode"] = "rebuilt_mobilenetv2"
    info["layers_matched"] = w_stats["layers_matched"]
    info["layers_total"] = w_stats["layers_total"]
    if w_stats["load_error"]:
        info["error"] = f"{info['error']} | {w_stats['load_error']}".strip(" |")
    return rebuilt, labels, info


def _normalize_tensor(out):
    if isinstance(out, dict):
        out = next(iter(out.values()))
    elif isinstance(out, (list, tuple)):
        out = out[0]
    return out


def run_keras_prediction(model, data: np.ndarray, num_classes: int) -> np.ndarray:
    import tensorflow as tf

    x = tf.convert_to_tensor(np.nan_to_num(np.asarray(data, dtype=np.float32), nan=0.0), dtype=tf.float32)
    out = model(x, training=False)
    out = _normalize_tensor(out)

    probs = out.numpy() if hasattr(out, "numpy") else np.asarray(out, dtype=np.float32)
    probs = np.asarray(probs, dtype=np.float32)
    if probs.ndim > 1:
        probs = probs[0]

    if probs.size != num_classes:
        if probs.size > num_classes:
            probs = probs[:num_classes]
        else:
            probs = np.pad(probs, (0, num_classes - probs.size), mode="constant")

    if not np.isfinite(probs).all():
        raise ValueError("Model output contained NaN/Inf values.")

    total = float(np.sum(probs))
    if np.any(probs < 0) or not np.isclose(total, 1.0, atol=1e-2):
        shifted = probs - np.max(probs)
        probs = tf.nn.softmax(shifted).numpy().astype(np.float32)
        total = float(np.sum(probs))

    if total > 0 and np.isfinite(total):
        probs = probs / total
    return probs


if "history" not in st.session_state:
    st.session_state.history = []

st.title("♻️ EcoSort AI — Dry, Wet & E-Waste Identifier")
st.caption("Powered by Python (Streamlit), Google Teachable Machine & MIT RAISE Playground")

c1, c2, c3 = st.columns(3)
with c1:
    st.info("**Dry Waste → Blue Bin**\n\nPlastic, paper, cardboard, metal & glass")
with c2:
    st.success("**Wet Waste → Green Bin**\n\nFood scraps, peels, tea leaves & leaves")
with c3:
    st.warning("**E-Waste → Special Drop-Off**\n\nPhones, cables, batteries & electronics")

tab_python, tab_tm_web, tab_mit = st.tabs([
    "🐍 Python AI Scanner (Keras)",
    "🌐 Live Teachable Machine URL",
    "🧩 MIT RAISE Playground Guide",
])

with tab_python:
    left, right = st.columns([1.05, 1])

    with left:
        st.subheader("1. Model Files")
        model_exists = os.path.exists("keras_model.h5") and os.path.exists("labels.txt")
        if model_exists:
            st.success("Loaded local `keras_model.h5` and `labels.txt`!")
        else:
            st.info(
                "Upload `keras_model.h5` and `labels.txt` (from Teachable Machine → Export → TensorFlow → Keras) "
                "into your GitHub repo next to `app.py` to run Python predictions here."
            )

        if st.button("Reload Model Cache"):
            st.cache_resource.clear()
            st.rerun()

        input_mode = st.radio("Choose input source", ["Use Webcam", "Upload Photo"], horizontal=True)
        uploaded_img = None
        if input_mode == "Upload Photo":
            f = st.file_uploader("Upload a waste photo", type=["jpg", "jpeg", "png", "webp"])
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
            st.markdown("Take a photo or upload an image on the left to classify it as **Dry Waste**, **Wet Waste**, or **E-Waste**.")
        elif not model_exists:
            st.warning(
                "Your local Teachable Machine Keras model isn't uploaded yet. "
                "Switch to the **Live Teachable Machine URL** tab to test right away with your shareable link!"
            )
        else:
            try:
                with st.spinner("Running prediction..."):
                    model, class_names, load_info = load_local_keras_model("keras_model.h5", "labels.txt")
                    img_fit = ImageOps.fit(uploaded_img, (224, 224), Image.Resampling.LANCZOS)
                    data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)
                    data[0] = (np.asarray(img_fit).astype(np.float32) / 127.5) - 1
                    preds = run_keras_prediction(model, data, num_classes=len(class_names))

                ranked = sorted(
                    [(class_names[i].split(" ", 1)[-1], float(np.clip(preds[i], 0.0, 1.0))) for i in range(len(class_names))],
                    key=lambda x: x[1],
                    reverse=True,
                )
                top_label, top_prob = ranked[0]
                cat_name, info = match_guide(top_label)

                if cat_name == "Wet Waste":
                    st.success(f"**Detected: {cat_name}** ({top_prob * 100:.1f}% confidence)")
                elif cat_name == "E-Waste":
                    st.warning(f"**Detected: {cat_name}** ({top_prob * 100:.1f}% confidence)")
                else:
                    st.info(f"**Detected: {cat_name}** ({top_prob * 100:.1f}% confidence)")

                st.markdown(f"**Recommended Bin:** `{info['bin']}`")
                st.write(info["advice"])
                st.caption(f"Tip: {info['tip']}")

                st.markdown("**Confidence Breakdown**")
                for lbl, prob in ranked:
                    safe_val = float(np.clip(prob, 0.0, 1.0)) if np.isfinite(prob) else 0.0
                    st.progress(safe_val, text=f"{lbl} — {safe_val * 100:.1f}%")

                with st.expander("Model Loader Status"):
                    st.write(load_info)

                st.session_state.history.insert(0, {
                    "Time": datetime.datetime.now().strftime("%H:%M:%S"),
                    "Category": cat_name,
                    "Confidence": f"{top_prob * 100:.1f}%",
                    "Bin": info["bin"],
                })
                st.session_state.history = st.session_state.history[:20]
            except Exception as exc:
                st.error(f"Could not run Keras prediction: {exc}")

    if st.session_state.history:
        st.divider()
        st.subheader("Scan History")
        st.dataframe(st.session_state.history, use_container_width=True, hide_index=True)

with tab_tm_web:
    st.subheader("Live Teachable Machine Scanner (Dry / Wet / E-Waste)")
    tm_url = st.text_input(
        "Paste your Teachable Machine shareable model URL",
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
            <div style="flex:1;min-width:240px;">
              <div id="top-result" style="font-size:18px;font-weight:800;margin-bottom:12px;color:#0f172a;"></div>
              <div id="label-container" style="font-size:15px;line-height:1.8;"></div>
            </div>
          </div>
        </div>
        <script src="https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@1.3.1/dist/tf.min.js"></script>
        <script src="https://cdn.jsdelivr.net/npm/@teachablemachine/image@0.8.3/dist/teachablemachine-image.min.js"></script>
        <script>
          const URL = "{clean_url}";
          let model, webcam, labelContainer, maxPredictions;
          function binMeta(name) {{
            const l = name.toLowerCase();
            if (l.includes("e-waste") || l.includes("ewaste") || l.includes("e waste") || l.includes("electronic"))
              return {{ color: "#4f46e5", bin: "Special E-Waste Drop-Off" }};
            if (l.includes("wet") || l.includes("organic") || l.includes("food"))
              return {{ color: "#15803d", bin: "Green Bin (Wet / Compost)" }};
            return {{ color: "#0284c7", bin: "Blue Bin (Dry Recyclables)" }};
          }}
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
            const top = prediction[0];
            const topMeta = binMeta(top.className);
            document.getElementById("top-result").innerHTML =
              `<span style="color:${{topMeta.color}};">${{top.className}}</span> →${{topMeta.bin}}`;
            for (let i = 0; i < maxPredictions; i++) {{
              const pct = (prediction[i].probability * 100).toFixed(1);
              const meta = binMeta(prediction[i].className);
              labelContainer.childNodes[i].innerHTML =
                `<div style="margin-bottom:8px;"><strong>${{prediction[i].className}}</strong>:${{pct}}%
                 <div style="height:10px;background:#e2e8f0;border-radius:99px;overflow:hidden;">
                   <div style="height:100%;width:${{pct}}\%;background:${{meta.color}};"></div>
                 </div></div>`;
            }}
            window.requestAnimationFrame(loop);
          }}
        </script>
        """
        components.html(embedded_html, height=400)
    else:
        st.markdown(
            "1. Open [Teachable Machine](https://teachablemachine.withgoogle.com/train/image)\n"
            "2. Create **exactly 3 classes**: `Dry Waste`, `Wet Waste`, and `E-Waste`\n"
            "3. Record 30–50 images for each class, then click **Train Model**\n"
            "4. Click **Export Model → Upload my model → Copy link** and paste it above."
        )

with tab_mit:
    st.subheader("Use the Exact Same 3-Class Model in MIT RAISE Playground")
    st.markdown(
        """
1. Open **[MIT RAISE Playground](https://playground.raise.mit.edu/)** in your browser.
2. Add the **Image Classification / Teachable Machine** extension.
3. Paste your **Teachable Machine shareable URL** (same link used in Tab 2).
4. Build these blocks:
  - `when green flag clicked` → turn video on & load model URL
  - `when image
