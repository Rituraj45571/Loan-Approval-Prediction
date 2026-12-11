import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Main project directory
BASE_DIR = Path(__file__).resolve().parent

# Model directory
MODEL_DIR = BASE_DIR / "folder"

# Load trained model
model = joblib.load(
    MODEL_DIR / "loan_approval_model.pkl"
)

# Load feature names
features = joblib.load(
    MODEL_DIR / "model_features.pkl"
)