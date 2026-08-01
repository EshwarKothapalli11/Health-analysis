"""
main.py — Application entry point for HealthSense AI.

Loads trained models, scalers, and exposes/launches the Gradio web interface.
"""

import os
import sys
import pickle
import warnings
from fastapi import FastAPI
import gradio as gr

warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import config
from src.ui.app import create_app
from src.fusion.fusion_engine import HealthFusionEngine

# Check and generate output directories if they miss
os.makedirs(config.MODELS_DIR, exist_ok=True)
os.makedirs(config.SCALERS_DIR, exist_ok=True)
os.makedirs(config.PLOTS_DIR, exist_ok=True)

# Paths — Diabetes & Heart use .pkl (Stacking Ensemble), Mental uses .keras LSTM
diabetes_model_path = os.path.join(config.MODELS_DIR, 'diabetes_best.pkl')
heart_model_path = os.path.join(config.MODELS_DIR, 'heart_best.pkl')
mental_model_keras_path = os.path.join(config.MODELS_DIR, 'mental_best.keras')
mental_model_h5_path = os.path.join(config.MODELS_DIR, 'mental_best.h5')
mental_threshold_path = os.path.join(config.MODELS_DIR, 'mental_threshold.json')

diabetes_scaler_path = os.path.join(config.SCALERS_DIR, 'diabetes_scaler.pkl')
heart_scaler_path = os.path.join(config.SCALERS_DIR, 'heart_scaler.pkl')
tokenizer_pkl_path = os.path.join(config.SCALERS_DIR, 'mental_tokenizer.pkl')

# Deprecated DistilBERT paths (fallback only)
mental_distilbert_dir = config.MENTAL_DISTILBERT_DIR
mental_tokenizer_dir = config.MENTAL_TOKENIZER_DIR

# Check if models exist
missing_files = []
for path in [diabetes_model_path, heart_model_path,
             diabetes_scaler_path, heart_scaler_path]:
    if not os.path.exists(path):
        missing_files.append(path)

# Mental model: check .keras first, then .h5 fallback, then DistilBERT fallback
mental_model_path = None
if os.path.exists(mental_model_keras_path) and os.path.exists(tokenizer_pkl_path):
    mental_model_path = mental_model_keras_path
elif os.path.exists(mental_model_h5_path) and os.path.exists(tokenizer_pkl_path):
    mental_model_path = mental_model_h5_path
use_lstm = mental_model_path is not None
use_distilbert_fallback = (
    os.path.isdir(mental_distilbert_dir) and os.path.isdir(mental_tokenizer_dir)
)

if not use_lstm and not use_distilbert_fallback:
    missing_files.append(mental_model_keras_path)

# Create FastAPI app instance
app = FastAPI()

if missing_files:
    print("\n[WARNING/ERROR] Missing required model or scaler files:")
    for f in missing_files:
        print(f"  - {f}")
    @app.get("/")
    def read_root():
        return {
            "status": "error",
            "message": "Missing model or preprocessor files. Please ensure all model artifacts are uploaded.",
            "missing_files": [os.path.basename(f) for f in missing_files]
        }
else:
    try:
        print("[INFO] Loading models...")
        # Diabetes & Heart: Stacking Ensemble (pickle)
        with open(diabetes_model_path, 'rb') as f:
            diabetes_model = pickle.load(f)
        with open(heart_model_path, 'rb') as f:
            heart_model = pickle.load(f)

        # Mental: LSTM (primary) or DistilBERT (fallback)
        mental_threshold = 0.5
        if use_lstm:
            print(f"[INFO] Loading BiLSTM mental health model from {os.path.basename(mental_model_path)}...")
            print(f"Loading mental model from: {mental_model_path}")
            from training.models.mental_model import LSTMMentalHealthModel
            mental_model = LSTMMentalHealthModel.load(
                mental_model_path,
                tokenizer_pkl_path,
                mental_threshold_path,
            )
            tokenizer = mental_model.tokenizer
            mental_threshold = mental_model.threshold
            print(f"[INFO] Mental model loaded with threshold={mental_threshold:.2f}")
        elif use_distilbert_fallback:
            print("[INFO] Loading DistilBERT mental health model (fallback)...")
            from training.models.mental_model import LSTMMentalHealthModel
            # If DistilBERT files exist but no LSTM, try loading as-is
            import tensorflow as tf
            mental_model = tf.keras.models.load_model(mental_model_h5_path, compile=False)
            with open(tokenizer_pkl_path, 'rb') as f:
                tokenizer = pickle.load(f)

        print("[INFO] Loading preprocessors...")
        with open(diabetes_scaler_path, 'rb') as f:
            diabetes_scaler = pickle.load(f)
        with open(heart_scaler_path, 'rb') as f:
            heart_scaler = pickle.load(f)

        print("[INFO] Initializing Multi-Modal Fusion Engine...")
        fusion_engine = HealthFusionEngine()

        print("[INFO] Building Web UI...")
        gradio_app = create_app(
            diabetes_model=diabetes_model,
            heart_model=heart_model,
            mental_model=mental_model,
            diabetes_scaler=diabetes_scaler,
            heart_scaler=heart_scaler,
            tokenizer=tokenizer,
            fusion_engine=fusion_engine,
            mental_threshold=mental_threshold,
        )

        # Mount Gradio app onto FastAPI
        app = gr.mount_gradio_app(app, gradio_app, path="/")

    except Exception as e:
        error_msg = str(e)
        print(f"\n[ERROR] Failed to initialize application: {error_msg}")
        @app.get("/")
        def read_root():
            return {"status": "error", "message": f"Initialization failed: {error_msg}"}

def main():
    print("=" * 60)
    print("  [APP] Launching HealthSense AI")
    print("=" * 60)
    if missing_files:
        print("Starting in Error Mode. Missing files.")

    print("\n" + "=" * 60)
    print("  [OK] READY! Launching web server...")
    print("=" * 60)

    import uvicorn
    port = int(os.environ.get("PORT", 7860))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)

if __name__ == "__main__":
    main()
