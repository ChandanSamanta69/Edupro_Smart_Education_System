
import json
from pathlib import Path
 
import joblib
import pandas as pd
import streamlit as st
 
ARTIFACT_DIR = Path(__file__).parent.parent / "artifacts"
 
st.set_page_config(
    page_title="EduPro Instructor Performance Predictor",
    page_icon="🎓",
    layout="centered",
)
 
 
@st.cache_resource
def load_model():
    return joblib.load(ARTIFACT_DIR / "model.joblib")
 
 
@st.cache_data
def load_metadata():
    with open(ARTIFACT_DIR / "metadata.json") as f:
        return json.load(f)
 
 
@st.cache_data
def load_feature_importance():
    path = ARTIFACT_DIR / "feature_importance.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {}
 
 
@st.cache_data
def load_metrics():
    with open(ARTIFACT_DIR / "metrics.json") as f:
        return json.load(f)
 
 
model = load_model()
meta = load_metadata()
importances = load_feature_importance()
metrics = load_metrics()
 
st.title("🎓 EduPro Instructor Performance Predictor")
st.caption(
    "Predicts an instructor's expected learner rating (1–5) from demographic "
    "and experience attributes, based on the analysis in "
    "*Instructor Performance and Course Quality Evaluation on EduPro*."
)
 
with st.sidebar:
    st.header("About this model")
    st.write(
        f"**Algorithm:** {meta.get('best_model', 'N/A')}\n\n"
        f"**Test R²:** {metrics['results'][meta['best_model']]['r2']}\n\n"
        f"**Test MAE:** {metrics['results'][meta['best_model']]['mae']} rating points"
    )