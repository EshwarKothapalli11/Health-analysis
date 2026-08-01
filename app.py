"""
app.py — Main entry point for Hugging Face Spaces.
"""

import os
import sys
import pickle
import warnings

warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['KERAS_BACKEND'] = 'torch'

import config
from src.ui.app import create_app
from src.fusion.fusion_engine import HealthFusionEngine

# Check and generate output directories if they miss
os.makedirs(config.MODELS_DIR, exist_ok=True)
os.makedirs(config.SCALERS_DIR, exist_ok=True)
os.makedirs(config.PLOTS_DIR, exist_ok=True)

# Paths — Diabetes & Heart use .pkl (Stacking Ensemble), Mental uses .keras or .h5 fallback
diabetes_model_path = os.path.join(config.MODELS_DIR, 'diabetes_best.pkl')
heart_model_path = os.path.join(config.MODELS_DIR, 'heart_best.pkl')
mental_distilbert_dir = config.MENTAL_DISTILBERT_DIR
mental_tokenizer_dir = config.MENTAL_TOKENIZER_DIR
mental_model_keras_path = os.path.join(config.MODELS_DIR, 'mental_best.keras')
mental_model_h5_path = os.path.join(config.MODELS_DIR, 'mental_best.h5')

diabetes_scaler_path = os.path.join(config.SCALERS_DIR, 'diabetes_scaler.pkl')
heart_scaler_path = os.path.join(config.SCALERS_DIR, 'heart_scaler.pkl')
tokenizer_pkl_path = os.path.join(config.SCALERS_DIR, 'mental_tokenizer.pkl')

# Check if models exist
missing_files = []
for path in [diabetes_model_path, heart_model_path,
             diabetes_scaler_path, heart_scaler_path]:
    if not os.path.exists(path):
        missing_files.append(path)

# Resolve mental model path: prefer .keras, then .h5
if os.path.exists(mental_model_keras_path) and os.path.exists(tokenizer_pkl_path):
    mental_model_path = mental_model_keras_path
elif os.path.exists(mental_model_h5_path) and os.path.exists(tokenizer_pkl_path):
    mental_model_path = mental_model_h5_path
else:
    mental_model_path = None
    missing_files.append(mental_model_keras_path)

if missing_files:
    print("\n[ERROR] Missing required model or scaler files:")
    for f in missing_files:
        print(f"  - {f}")
    sys.exit(1)

try:
    print("[INFO] Loading models...")
    # Diabetes & Heart: Stacking Ensemble (pickle)
    with open(diabetes_model_path, 'rb') as f:
        diabetes_model = pickle.load(f)
    with open(heart_model_path, 'rb') as f:
        heart_model = pickle.load(f)

    # Mental: Deep Learning Architecture (.keras or .h5)
    print(f"[INFO] Loading Mental Health Deep Learning model ({os.path.basename(mental_model_path)})...")
    print(f"Loading mental model from: {mental_model_path}")
    import keras
    from training.models.optimize_mental import Attention
    mental_model = keras.models.load_model(mental_model_path, custom_objects={'Attention': Attention}, compile=False)
    with open(tokenizer_pkl_path, 'rb') as f:
        tokenizer_data = pickle.load(f)
    if isinstance(tokenizer_data, dict) and tokenizer_data.get("type") == "huggingface":
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_data["path"])
    else:
        tokenizer = tokenizer_data

    # Load optimal threshold if exists
    mental_threshold = 0.5
    thresh_path = os.path.join(config.MODELS_DIR, "mental_threshold.json")
    if os.path.exists(thresh_path):
        import json
        with open(thresh_path, "r") as f:
            t_data = json.load(f)
            mental_threshold = t_data.get("optimal_threshold", 0.5)
        print(f"[INFO] Using Optimized Mental Health Threshold: {mental_threshold}")

    print("[INFO] Loading preprocessors...")
    with open(diabetes_scaler_path, 'rb') as f:
        diabetes_scaler = pickle.load(f)
    with open(heart_scaler_path, 'rb') as f:
        heart_scaler = pickle.load(f)

except Exception as e:
    print(f"\n[ERROR] Failed to load models or scalers: {e}")
    sys.exit(1)

print("[INFO] Initializing Multi-Modal Fusion Engine...")
fusion_engine = HealthFusionEngine()

print("[INFO] Building Web UI...")
demo = create_app(
    diabetes_model=diabetes_model,
    heart_model=heart_model,
    mental_model=mental_model,
    diabetes_scaler=diabetes_scaler,
    heart_scaler=heart_scaler,
    tokenizer=tokenizer,
    fusion_engine=fusion_engine,
    mental_threshold=mental_threshold
)

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  READY! Launching web server...")
    print("=" * 60)
    port = int(os.environ.get("PORT", 7860))
    demo.launch(server_name="0.0.0.0", server_port=port)
