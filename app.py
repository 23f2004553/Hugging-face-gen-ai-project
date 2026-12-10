"""
Industrial Surface Defect Segmentation - Streamlit Web App
Student: Aditya Vaidya (23f2004553) | Course: BSDA2001P (IIT Madras)
"""

import io
import os
import threading
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import torch

from inference import (
    DEFECTS,
    DEFECT_HEX,
    DEFAULT_SETTINGS,
    IMG_H,
    IMG_W,
    load_ensemble_models,
    masks_to_rle_dict,
    postprocess_probs,
    predict_ensemble_batch,
    preprocess_pil_image,
    render_overlay,
    rle_decode,
)

DEPLOY_DIR = Path(__file__).resolve().parent
SAMPLES_DIR = DEPLOY_DIR / "samples"
SAMPLE_GT_PATH = SAMPLES_DIR / "sample_gt.csv"
PRECOMPUTED_PATH = SAMPLES_DIR / "precomputed_preds.npz"
MODELS_DIR = DEPLOY_DIR / "models"
MAX_UPLOAD_BATCH = 8

_MODEL_LOAD_LOCK = threading.Lock()


st.set_page_config(
    page_title="Surface Defect Segmentation (23f2004553)",
    layout="wide",
)


def _file_cache_key(path: Path):
    stat = path.stat()
    return (str(path), stat.st_mtime_ns, stat.st_size)


@st.cache_data(show_spinner=False)
def load_sample_gt(cache_key):
    path_str = cache_key[0]
    return pd.read_csv(path_str, keep_default_na=False)


@st.cache_data(show_spinner=False)
def load_precomputed_preds(cache_key):
    path_str = cache_key[0]
    with np.load(path_str, allow_pickle=False) as data:
        image_ids = [str(x) for x in data["image_ids"]]
        probs_off = np.array(data["probs_tta_off"], dtype=np.float32)
        probs_on = np.array(data["probs_tta_on"], dtype=np.float32)
    id_to_idx = {img_id: idx for idx, img_id in enumerate(image_ids)}
    return id_to_idx, probs_off, probs_on


@st.cache_resource(show_spinner="Loading segmentation models...")
def get_cached_models():
    with _MODEL_LOAD_LOCK:
        return load_ensemble_models(models_dir=MODELS_DIR)


def _pil_to_png_bytes(pil_img: Image.Image) -> bytes:
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return buf.getvalue()


def _render_sidebar():
    st.sidebar.header("Settings")
    use_tta = st.sidebar.toggle(
        "Use 4-view TTA",
        value=True,
        help="Averages predictions across original, horizontal flip, vertical flip, and both flips.",
    )
    opacity = st.sidebar.slider(
        "Mask opacity",
        min_value=0.10,
        max_value=0.90,
        value=0.55,
        step=0.05,
    )

    settings = {}
    with st.sidebar.expander("Per-class threshold and min-area overrides", expanded=False):
        st.caption("Defaults match the calibrated notebook settings.")
        for defect in DEFECTS:
            def_thr, def_area = DEFAULT_SETTINGS[defect]
            st.markdown(f"**{defect}**")
            thr = st.slider(
                f"{defect} threshold",
                min_value=0.05,
                max_value=0.80,
                value=float(def_thr),
                step=0.05,
                key=f"thr_{defect}",
            )
            area = st.number_input(
                f"{defect} min area (px)",
                min_value=0,
                max_value=5000,
                value=int(def_area),
                step=50,
                key=f"area_{defect}",
            )
            settings[defect] = (float(thr), int(area))

    st.sidebar.subheader("Color legend")
    legend_rows = []
    for defect in DEFECTS:
        hex_code = DEFECT_HEX[defect]
        legend_rows.append(
            f"<div style='display:flex;align-items:center;gap:8px;margin-bottom:4px;'>"
            f"<span style='display:inline-block;width:14px;height:14px;background:{hex_code};"
            f"border-radius:3px;border:1px solid #444;'></span>"
            f"<span><code>{defect}</code></span>"
            f"</div>"
        )
    st.sidebar.markdown("".join(legend_rows), unsafe_allow_html=True)
    return use_tta, opacity, settings


def _render_sample_mode(use_tta, opacity, settings):
    if not SAMPLE_GT_PATH.is_file() or not PRECOMPUTED_PATH.is_file():
        st.error("Precomputed sample files were not found in deploy/samples/.")
        return

    gt_df = load_sample_gt(_file_cache_key(SAMPLE_GT_PATH))
    id_to_idx, probs_off, probs_on = load_precomputed_preds(_file_cache_key(PRECOMPUTED_PATH))

    options = []
    label_to_row = {}
    for _, row in gt_df.iterrows():
        img_id = str(row["image_id"])
        combo = str(row["combo_label"])
        split_src = str(row["split_source"])
        label = f"{combo} — {img_id} ({split_src})"
        options.append(label)
        label_to_row[label] = row

    selected_label = st.selectbox("Select sample combination", options, index=0)
    row = label_to_row[selected_label]
    img_id = str(row["image_id"])
    img_path = SAMPLES_DIR / "images" / f"{img_id}.jpg"

    if not img_path.is_file():
        st.error(f"Sample image missing: {img_path}")
        return

    with Image.open(img_path) as raw_img:
        orig_img = raw_img.convert("RGB")

    idx = id_to_idx[img_id]
    probs_4hw = probs_on[idx] if use_tta else probs_off[idx]
    pred_masks = postprocess_probs(probs_4hw, settings=settings)

    gt_masks = {}
    for defect in DEFECTS:
        rle_val = str(row[defect]).strip()
        gt_masks[defect] = rle_decode(rle_val, IMG_H, IMG_W) if rle_val else np.zeros((IMG_H, IMG_W), dtype=np.uint8)

    pred_overlay = render_overlay(orig_img, pred_masks, opacity=opacity)
    gt_overlay = render_overlay(orig_img, gt_masks, opacity=opacity)

    st.image(orig_img, caption=f"Input strip: {img_id} ({IMG_W} x {IMG_H})", width="stretch")

    col_pred, col_gt = st.columns(2)
    with col_pred:
        st.subheader("Predicted Overlay")
        st.image(pred_overlay, caption="TTA On (4-view)" if use_tta else "TTA Off (single view)", width="stretch")
    with col_gt:
        st.subheader("Ground Truth Overlay")
        st.image(gt_overlay, caption=f"Ground truth: {row['combo_label']}", width="stretch")

    rle_pred = masks_to_rle_dict(pred_masks, empty_token="")
    table_rows = []
    for defect in DEFECTS:
        pred_px = int(pred_masks[defect].sum())
        gt_px = int(gt_masks[defect].sum())
        thr, min_area = settings[defect]
        table_rows.append({
            "Defect": defect,
            "Threshold": thr,
            "Min area (px)": min_area,
            "Predicted pixels": pred_px,
            "Ground truth pixels": gt_px,
            "Predicted status": "Present" if pred_px > 0 else "Empty",
            "Ground truth status": "Present" if gt_px > 0 else "Empty",
            "Predicted RLE (preview)": (rle_pred[defect][:60] + "...") if len(rle_pred[defect]) > 60 else (rle_pred[defect] or "(empty)"),
        })

    st.subheader("Pixel Counts & Mask Summary")
    st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)


def _render_upload_mode(use_tta, opacity, settings):
    st.write(f"Upload up to {MAX_UPLOAD_BATCH} steel strip images (`jpg`, `jpeg`, `png`). Native competition size is `{IMG_W} x {IMG_H}`.")
    uploaded_files = st.file_uploader(
        "Upload inspection images",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
    )

    if not uploaded_files:
        st.info("Upload one or more images to run live ensemble segmentation.")
        return

    if len(uploaded_files) > MAX_UPLOAD_BATCH:
        st.warning(f"Maximum batch size is {MAX_UPLOAD_BATCH} images to fit free-tier memory. Only the first {MAX_UPLOAD_BATCH} images will be processed.")
        uploaded_files = uploaded_files[:MAX_UPLOAD_BATCH]

    if not st.button("Run Segmentation", type="primary"):
        return

    try:
        loaded_models = get_cached_models()
    except Exception as exc:
        st.error(str(exc))
        return

    tensors = []
    processed_items = []
    for f in uploaded_files:
        with Image.open(f) as raw:
            tensor, rgb_img, was_resized, orig_size = preprocess_pil_image(raw)
        tensors.append(tensor)
        processed_items.append((f.name, rgb_img, was_resized, orig_size))

    batch = torch.stack(tensors, dim=0)
    with st.spinner("Running ensemble inference on CPU..."):
        probs_batch = predict_ensemble_batch(loaded_models, batch, tta=use_tta)

    summary_rows = []
    csv_rows = []
    row_id = 1

    for idx, (filename, rgb_img, was_resized, orig_size) in enumerate(processed_items):
        image_id = os.path.splitext(filename)[0]
        pred_masks = postprocess_probs(probs_batch[idx], settings=settings)
        overlay = render_overlay(rgb_img, pred_masks, opacity=opacity)
        rle_dict = masks_to_rle_dict(pred_masks, empty_token=" ")

        detected = [d for d in DEFECTS if pred_masks[d].sum() > 0]
        summary_rows.append({
            "Image": filename,
            "Original size": f"{orig_size[0]} x {orig_size[1]}",
            "Resized to 800x128": "Yes" if was_resized else "No",
            "Detected defects": ", ".join(detected) if detected else "None (Clean)",
            "defect_a (px)": int(pred_masks["defect_a"].sum()),
            "defect_b (px)": int(pred_masks["defect_b"].sum()),
            "defect_c (px)": int(pred_masks["defect_c"].sum()),
            "defect_d (px)": int(pred_masks["defect_d"].sum()),
        })

        for defect in DEFECTS:
            csv_rows.append({
                "ID": row_id,
                "image_id": image_id,
                "defect_type": defect,
                "mask_rle": rle_dict[defect],
            })
            row_id += 1

        st.markdown(f"#### {filename}")
        if was_resized:
            st.caption(f"Note: resized from {orig_size[0]} x {orig_size[1]} to {IMG_W} x {IMG_H} for model input.")
        st.image(overlay, caption=f"Predicted overlay — {filename}", width="stretch")
        st.download_button(
            label=f"Download overlay PNG ({image_id})",
            data=_pil_to_png_bytes(overlay),
            file_name=f"{image_id}_overlay.png",
            mime="image/png",
            key=f"dl_png_{idx}_{filename}",
        )

    st.subheader("Batch Summary")
    st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)

    csv_df = pd.DataFrame(csv_rows, columns=["ID", "image_id", "defect_type", "mask_rle"])
    st.download_button(
        label="Download RLE Masks CSV",
        data=csv_df.to_csv(index=False).encode("utf-8"),
        file_name="predicted_masks_rle.csv",
        mime="text/csv",
        width="content",
    )


def _render_about_tab():
    st.subheader("Project & Dataset Overview")
    st.markdown(
        """
- **Course:** BSDA2001P — Deep Learning & Generative AI Project (IIT Madras)
- **Student:** Aditya Vaidya (`23f2004553`)
- **Task:** Multi-label pixel-level segmentation of four industrial steel surface defect classes (`defect_a`, `defect_b`, `defect_c`, `defect_d`).
- **Dataset:** `11,393` training images (`80%` train / `10%` calibration / `10%` selection, stratified by rarest defect) and `3,000` test images at `128 x 800` resolution.
- **Preprocessing:** Converted to 3-channel RGB, scaled to `[0, 1]`, normalized with ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`.
        """
    )

    st.subheader("Final Ensemble & Scores")
    st.markdown(
        """
- **Selected Candidate (`pretrained_blend_0.25_four_flip`):**
  - **25%** `ResNetUNet` (ResNet-34 ImageNet encoder, 24.4M params, Selection score: `0.7150`)
  - **75%** `DeepLabModel` (DeepLabV3 ResNet-50 backbone, 39.6M params, Selection score: `0.7311`)
  - **4-View TTA:** Averages sigmoid probabilities across original, horizontal flip, vertical flip, and both flips.
- **Validation Calibration Score:** `0.7702` | **Validation Selection Score:** `0.7515` | **Kaggle Score:** `0.69522`
        """
    )

    st.subheader("Calibrated Post-Processing Rules")
    post_df = pd.DataFrame([
        {"Defect": d, "Probability Threshold": DEFAULT_SETTINGS[d][0], "Minimum Mask Area (px)": DEFAULT_SETTINGS[d][1]}
        for d in DEFECTS
    ])
    st.dataframe(post_df, width="stretch", hide_index=True)
    st.caption("Masks are kept when total positive pixel count for `(image, defect)` meets or exceeds the minimum area.")


def main():
    st.title("Industrial Surface Defect Segmentation")
    st.caption("BSDA2001P Project Deployment | Aditya Vaidya (23f2004553) | ResNet-34 U-Net (0.25) + DeepLabV3 ResNet-50 (0.75)")

    use_tta, opacity, settings = _render_sidebar()

    tab_inspect, tab_about = st.tabs(["Inspect Image", "About"])
    with tab_inspect:
        mode = st.radio(
            "Inspection mode",
            ["Sample Images", "Upload Images"],
            horizontal=True,
        )
        if mode == "Sample Images":
            _render_sample_mode(use_tta, opacity, settings)
        else:
            _render_upload_mode(use_tta, opacity, settings)

    with tab_about:
        _render_about_tab()


if __name__ == "__main__":
    main()
