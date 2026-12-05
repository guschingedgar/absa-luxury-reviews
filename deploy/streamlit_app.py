"""Entry point for Streamlit Community Cloud.

The trained model is too big for GitHub, so it lives in a public Hugging Face repository.
This file downloads it once (it is then kept on disk), tells the demo where it is,
and runs the normal demo, app.py, from the root of the repository.
"""

import os
import runpy
import sys
from pathlib import Path

import streamlit as st
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent.parent
MODEL_REPO = "guschingedgar/absa-luxury-roberta"


@st.cache_resource(show_spinner=False)
def download_model() -> str:
    """Download the model the first time the app starts, and reuse it after that."""
    return snapshot_download(MODEL_REPO)


model_dir = download_model()
os.environ["MODEL_DIR"] = model_dir
os.environ["LUXURY_SUMMARY"] = str(Path(model_dir) / "luxury_aspect_summary.csv")

# app.py imports the project's own packages (src, models), which sit at the root
sys.path.insert(0, str(ROOT))
runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
