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


@st.cache_resource
def load_local_keras_model(model_path: str, labels_path: str):
    from keras.models import load_model
    from keras.layers import DepthwiseConv2D

    # Compatibility fix for Teachable Machine Keras 2 models running on Keras 3
    class CompatDepthwiseConv2D(DepthwiseConv2D):
        def __init__(self, *args, **kwargs):
            kwargs.pop("groups", None)
            super().__init__(*args, **kwargs)

    model = load_model(
        model_path,
        compile=False,
        custom_objects={"DepthwiseConv2D": CompatDepthwiseConv2D},
    )
    with open(labels_path, "r", encoding="utf-8") as f:
        labels = [line.strip() for line in f.readlines() if line.strip()]
    return model, labels


def _extract_tensor(output):
    if isinstance(output, dict):
        return next(iter(output.values()))
    if isinstance(output, (list, tuple)):
        return output[0]
    return output


def _call_layer_safely(layer, tensor):
    import tensorflow as tf

    t = tf.convert_to_tensor(tensor, dtype=tf.float32)

    input_names = []
    if hasattr(layer, "input_names") and layer.input_names:
        input_names = list(layer.input_names)
    elif hasattr(layer, "inputs") and layer.inputs:
        for inp in layer.inputs:
            name = getattr(inp, "name", "")
            if name:
                input_names.append(name.split(":")[0])

    if len(input_names) == 1:
        try:
            out = layer({input_names[0]: t}, training=False)
            return _extract_tensor(out)
        except Exception:
            pass

    try:
        return _extract_tensor(layer(t, training=False))
    except TypeError:
        return _extract_tensor(layer(t))


def run_keras_prediction(model, data: np.ndarray) -> np.ndarray:
    import tensorflow as tf

    x = tf.convert_to_tensor(np.asarray(data, dtype=np.float32), dtype=tf.float32)

    # Attempt 1: Direct single-tensor call
    try:
        out = model(x, training=False)
        probs = _extract_tensor(out).numpy()
        probs = np.asarray(probs, dtype=np.float32)
        if probs.ndim > 1:
            probs = probs[0]
        if np.any(probs < 0) or not np.isclose(np.sum(probs), 1.0, atol=1e-2):
            probs = tf.nn.softmax(probs).numpy()
        return probs
    except Exception:
        pass

    # Attempt 2: Step through top-level layers one tensor at a time
    current = x
    for layer in model.layers:
        if layer.__class__.__name__ == "InputLayer":
            continue
        current = _call_layer_safely(layer, current)

    probs = current.numpy() if hasattr(current, "numpy") else np.asarray(current, dtype=np.float32)
    probs = np.asarray(probs, dtype=np.float32)
    if probs.ndim > 1:
        probs = probs[0]
    if np.any(probs < 0) or not np.isclose(np.sum(probs), 1.0, atol=1e-2):
        probs = tf.nn.softmax(probs).numpy()
    return probs


if "history" not in st.session_state:
    st.session_state.history = []

st.title("♻️ EcoSort AI — Dry, Wet & E-Waste Identifier")
st.caption("Powered by Python (Streamlit), Google Teachable Machine & MIT RAISE Playground")

# Quick 3-bin overview strip
c1, c2, c3 = st.columns(3)
with c1:
    st.info("**Dry Waste → Blue Bin**\n\nPlastic, paper, cardboard, metal & glass")
with c2:
    st.success("**Wet Waste → Green Bin**\n\nFood scraps, peels, tea leaves & leaves")
with c3:
    st.warning("**E-Waste → Special Drop-Off**\n\nPhones, cables, batteries & electronics")

tab_python,
