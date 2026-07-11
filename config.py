"""
config.py — Central configuration for HealthSense AI.

Contains paths, dataset URLs, preprocessing constants, and hyperparameters
for all three model modules (Diabetes, Heart, Mental Health).
"""

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, 'data')
MODELS_DIR = os.path.join(BASE_DIR, 'artifacts', 'models')
SCALERS_DIR = os.path.join(BASE_DIR, 'artifacts', 'scalers')
PLOTS_DIR = os.path.join(BASE_DIR, 'artifacts', 'plots')
SHAP_DIR = os.path.join(BASE_DIR, 'artifacts', 'shap')
LOGS_DIR = os.path.join(BASE_DIR, 'artifacts', 'logs')
HYPERPARAMS_DIR = os.path.join(BASE_DIR, 'artifacts', 'hyperparams')

# Dataset URLs
DIABETES_URL = 'https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv'
HEART_URL = 'https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data'
MENTAL_HEALTH_URL = 'https://raw.githubusercontent.com/AhmedSSoliman/sentiment-analysis-for-mental-health-Combined-Data/main/sentiment-analysis-for-mental-health-Combined%20Data.csv'

# Preprocessing Constants
DIABETES_COLUMNS = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
DIABETES_ZERO_IMPUTE_COLS = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']

MAX_TEXT_LEN = 150
VOCAB_SIZE = 20000
OOV_TOKEN = '<OOV>'
TEST_SIZE = 0.2
RANDOM_STATE = 42

# ─────────────────────────────────────────────
# Deep Learning Hyperparameters (Mental Health BiLSTM)
# ─────────────────────────────────────────────
MENTAL_VOCAB_SIZE = 20000
MENTAL_EMBEDDING_DIM = 128
MENTAL_MAX_SEQ_LEN = 150
MENTAL_LSTM_UNITS = 128
MENTAL_DENSE_UNITS = 128
MENTAL_DROPOUT = 0.4
MENTAL_BATCH_SIZE = 64
MENTAL_LR = 1e-3
MENTAL_EPOCHS = 10
MENTAL_ES_PATIENCE = 3
MENTAL_LR_PATIENCE = 2
MENTAL_LR_FACTOR = 0.5
MENTAL_MIN_LR = 1e-6

# Legacy aliases (kept for backward compatibility)
LEARNING_RATE = 0.001
MAX_EPOCHS = 15
BATCH_SIZE = 32
EARLY_STOPPING_PATIENCE = 10
REDUCE_LR_PATIENCE = 5
REDUCE_LR_FACTOR = 0.5
MIN_LR = 1e-6

# ─────────────────────────────────────────────
# XGBoost Hyperparameters (Diabetes) — legacy defaults
# ─────────────────────────────────────────────
XGB_D_N_ESTIMATORS = 150
XGB_D_MAX_DEPTH = 3
XGB_D_LEARNING_RATE = 0.01
XGB_D_SUBSAMPLE = 0.8
XGB_D_COLSAMPLE_BYTREE = 0.7
XGB_D_MIN_CHILD_WEIGHT = 5
XGB_D_GAMMA = 0.1
XGB_D_REG_ALPHA = 0.01
XGB_D_REG_LAMBDA = 1.0

# ─────────────────────────────────────────────
# XGBoost Hyperparameters (Heart Disease) — legacy defaults
# ─────────────────────────────────────────────
XGB_H_N_ESTIMATORS = 100
XGB_H_MAX_DEPTH = 4
XGB_H_LEARNING_RATE = 0.05
XGB_H_SUBSAMPLE = 0.9
XGB_H_COLSAMPLE_BYTREE = 0.8
XGB_H_MIN_CHILD_WEIGHT = 5
XGB_H_GAMMA = 0.1
XGB_H_REG_ALPHA = 0.01
XGB_H_REG_LAMBDA = 1.0

# ─────────────────────────────────────────────
# Multi-Modal Fusion Configuration
# ─────────────────────────────────────────────
FUSION_WEIGHT_DIABETES = 0.35
FUSION_WEIGHT_HEART = 0.35
FUSION_WEIGHT_MENTAL = 0.30
MENTAL_AMPLIFICATION_ALPHA = 0.12

# ═════════════════════════════════════════════
# NEW — Optuna Hyperparameter Optimization
# ═════════════════════════════════════════════
OPTUNA_N_TRIALS = 1
OPTUNA_TIMEOUT = 600          # seconds per study
OPTUNA_CV_FOLDS = 2           # Stratified K-Fold splits

# ═════════════════════════════════════════════
# NEW — Stacking Ensemble Configuration
# ═════════════════════════════════════════════
STACKING_CV_FOLDS = 5
STACKING_META_C = 1.0         # Logistic Regression regularization

# ═════════════════════════════════════════════
# DEPRECATED — DistilBERT (kept for backward compatibility)
# The Mental Health module now uses BiLSTM. See MENTAL_* constants above.
# ═════════════════════════════════════════════
DISTILBERT_MODEL_NAME = 'distilbert-base-uncased'
DISTILBERT_MAX_LEN = 128
DISTILBERT_EPOCHS = 3
DISTILBERT_LR = 2e-5
DISTILBERT_BATCH_SIZE = 16
DISTILBERT_WARMUP_RATIO = 0.1
DISTILBERT_WEIGHT_DECAY = 0.05
DISTILBERT_GRAD_CLIP = 1.0
DISTILBERT_FP16 = False

# ─────────────────────────────────────────────
# Model artifact subdirectory for DistilBERT (deprecated)
# ─────────────────────────────────────────────
MENTAL_DISTILBERT_DIR = os.path.join(MODELS_DIR, 'mental_distilbert')
MENTAL_TOKENIZER_DIR = os.path.join(SCALERS_DIR, 'mental_tokenizer')

# ═════════════════════════════════════════════
# NEW — SHAP Explainability
# ═════════════════════════════════════════════
SHAP_MAX_DISPLAY = 20
SHAP_BACKGROUND_SAMPLES = 100

# ═════════════════════════════════════════════
# NEW — Logging Configuration
# ═════════════════════════════════════════════
LOG_FORMAT = '%(asctime)s [%(levelname)s] %(name)s — %(message)s'
LOG_DATE_FORMAT = '%Y-%m-%d %H:%M:%S'
LOG_LEVEL = 'INFO'
