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


def _collect_h5_weight_arrays(h5_group):
    arrays = []

    def visitor(name, obj):
        import h5py

        if isinstance(obj, h5py.Dataset):
            arrays.append((name.split("/")[-1], np.array(obj)))

    h5_group.visititems(visitor)
    return arrays


def _assign_weights_by_shape(model, h5_path: str):
    import h5py

    with h5py.File(h5_path, "r") as f:
        root = f["model_weights"] if "model_weights" in f else f
        saved_arrays = _collect_h5_weight_arrays(root)

    used_indices = set()

    def walk_layers(layer):
        sublayers = getattr(layer, "layers", None)
        if sublayers:
            for sub in sublayers:
                walk_layers(sub)
            return

        current_weights = layer.get_weights()
        if not current_weights:
            return

        matched = []
        for target_w in current_weights:
            found_idx = None
            for idx, (_, arr) in enumerate(saved_arrays):
                if idx in used_indices:
                    continue
                if arr.shape == target_w.shape:
                    found_idx = idx
                    break
            if found_idx is None:
                for idx, (_, arr) in enumerate(saved_arrays):
                    if arr.shape == target_w.shape:
                        found_idx = idx
                        break
            if found_idx is not None:
                used_indices.add(found_idx)
                matched.append(saved_arrays[found_idx][1].astype(target_w.dtype))
            else:
                matched.append(target_w)

        try:
            layer.set_weights(matched)
        except Exception:
            pass

    walk_layers(model)


@st.cache_resource
def load_local_keras_model(model_path: str, labels_path: str):
    import tensorflow as tf
    from keras.layers import DepthwiseConv2D, Dense

    class CompatDepthwiseConv2D(DepthwiseConv2D):
        def __init__(self, *args, **kwargs):
            kwargs.pop("groups", None)
            super().__init__(*args, **kwargs)

    custom_objects = {"DepthwiseConv2D": CompatDepthwiseConv2D}

    with open(labels_path, "r", encoding="utf-8") as f:
        labels = [line.strip() for line in f.readlines() if line.strip()]
    num_classes = len(labels) or 3

    try:
        model = tf.keras.models.load_model(
            model_path,
            compile=False,
            custom_objects=custom_objects,
            safe_mode=False,
        )
    except TypeError:
        model = tf.keras.models.load_model(
            model_path,
            compile=False,
            custom_objects=custom_objects,
        )
    except Exception:
        base = tf.keras.applications.MobileNetV2(
            input_shape=(224, 224, 3),
            include_top=False,
            weights=None,
            pooling="avg",
        )
        rebuilt = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(224, 224, 3)),
            base,
            Dense(100, activation="relu"),
            Dense(num_classes, activation="softmax"),
        ])
        _assign_weights_by_shape(rebuilt, model_path)
        model = rebuilt

    return model, labels


def run_keras_prediction(model, data: np.ndarray) -> np.ndarray:
    import tensorflow as tf

    x = tf.convert_to_tensor(np.asarray(data, dtype=np.float32), dtype=tf.float32)

    if isinstance(model, tf.keras.Sequential):
        current = x
        for layer in model.layers:
            if isinstance(layer, tf.keras.layers.InputLayer):
                continue
            if isinstance(layer, tf.keras.Model):
                inp_names = getattr(layer, "input_names", None) or []
                if len(inp_names) == 1:
                    try:
                        out = layer({inp_names[0]: current}, training=False)
                    except Exception:
                        out = layer(current, training=False)
                else:
                    out = layer(current, training=False)
            else:
                try:
                    out = layer(current, training=False)
                except TypeError:
                    out = layer(current)

            if isinstance(out, dict):
                out = next(iter(out.values()))
            elif isinstance(out, (
