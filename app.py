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
            next(iter(test_
