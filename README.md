# Surface Defect Segmentation — Live Deployment

Standalone `$0` Streamlit Community Cloud + Hugging Face Hub deployment for the **BSDA2001P Industrial Surface Defect Segmentation** ensemble (`unet_resnet34_pretrained` 25% + `deeplabv3_resnet50` 75% with 4-view TTA).

## Folder Contents

- `app.py` — Streamlit UI (`Inspect Image` with instant sample inspection + live upload inference, and `About` tab).
- `inference.py` — Standalone CPU inference, 4-view TTA, ensemble blending, per-class threshold/min-area rules, RLE codec, and Hugging Face Hub weight resolution.
- `samples/` — 15 representative images covering every defect combination present in the dataset (`sample_gt.csv` + `precomputed_preds.npz` for TTA on/off).
- `requirements.txt` — CPU-friendly Python dependencies.
- `.streamlit/config.toml` — Streamlit Community Cloud server and theme settings.

## Local Run

```bash
cd deploy
pip install -r requirements.txt
streamlit run app.py
```

If `.pth` files are placed in `deploy/models/`, `inference.py` loads them locally. Otherwise, it reads `HF_WEIGHTS_REPO` (environment variable or `.streamlit/secrets.toml`) and downloads `unet_resnet34_pretrained_best.pth` and `deeplabv3_resnet50_best.pth` from Hugging Face Hub.

## Deploying to Streamlit Community Cloud ($0)

1. Create a **Public** model repository on Hugging Face (e.g., `<hf_username>/surfaceguard-v2`).
2. Upload both weight files to that repository:
   - `unet_resnet34_pretrained_best.pth`
   - `deeplabv3_resnet50_best.pth`
3. Push this repository (without `deploy/models/*.pth`) to GitHub.
4. On [Streamlit Community Cloud](https://share.streamlit.io/), create a new app:
   - **Main file path:** `deploy/app.py`
   - **Secrets (TOML):**
     ```toml
     HF_WEIGHTS_REPO = "<hf_username>/<repo-name>"
     ```
