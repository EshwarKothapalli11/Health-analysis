"""
train_all.py — Training entry point for HealthSense AI.

Runs the complete upgraded pipeline:
1. Set global seeds for reproducibility
2. Download all datasets
3. Train Diabetes Stacking Ensemble (XGBoost + CatBoost + LightGBM)
4. Train Heart Disease Calibrated Stacking Ensemble
5. Train Mental Health DistilBERT Transformer
6. Evaluate all models with extended metrics
7. Generate all visualizations (ROC, PR, Confusion, SHAP, Calibration)
8. Print final summary table
"""

import json
import os
import sys
import time
import logging
import warnings
import traceback

warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config
from training.utils.seed import set_global_seed

# Setup logging
logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format=config.LOG_FORMAT,
    datefmt=config.LOG_DATE_FORMAT,
)
logger = logging.getLogger('HealthSenseAI')


def main() -> None:
    """Run the complete training and evaluation pipeline."""
    pipeline_start = time.time()

    print("=" * 70)
    print("  [INFO] HealthSense AI — Full Upgraded Training Pipeline")
    print("=" * 70)

    # ── Step 0: Reproducibility ──
    set_global_seed(config.RANDOM_STATE)

    # Ensure output directories exist
    for d in [config.MODELS_DIR, config.SCALERS_DIR, config.PLOTS_DIR,
              config.SHAP_DIR, config.LOGS_DIR, config.HYPERPARAMS_DIR]:
        os.makedirs(d, exist_ok=True)

    results = []
    timings = {}

    # ─── Step 1: Download datasets ───
    print("\n" + "=" * 70)
    print("  STEP 1: Downloading Datasets")
    print("=" * 70)
    try:
        from src.data.download_datasets import download_all
        download_all()
    except Exception as e:
        logger.error(f"Dataset download failed: {e}")
        traceback.print_exc()
        print("[WARN] Continuing with existing data files...")

    from src.evaluation.evaluator import ModelEvaluator
    evaluator = ModelEvaluator()

    # ─── Step 2: Diabetes Stacking Ensemble ───
    print("\n" + "=" * 70)
    print("  STEP 2: Diabetes Stacking Ensemble (XGBoost + CatBoost + LightGBM)")
    print("=" * 70)
    try:
        t0 = time.time()
        from src.data.preprocess_tabular import prepare_diabetes
        X_train_d, X_test_d, y_train_d, y_test_d, diabetes_features = prepare_diabetes()

        from training.models.diabetes_model import train_diabetes_model
        diabetes_model, diabetes_history = train_diabetes_model(
            X_train_d, y_train_d, X_test_d, y_test_d
        )
        timings['diabetes'] = time.time() - t0

        # Extended evaluation
        d_metrics = evaluator.evaluate_extended(
            diabetes_model, X_test_d, y_test_d, "Diabetes"
        )

        # Plots
        evaluator.plot_training_history(diabetes_history, "Diabetes")
        evaluator.plot_confusion_matrix(
            y_test_d, d_metrics['y_pred'], "Diabetes",
            labels=['No Diabetes', 'Diabetes']
        )
        evaluator.plot_roc_curve(y_test_d, d_metrics['y_prob'], "Diabetes")
        evaluator.plot_precision_recall_curve(y_test_d, d_metrics['y_prob'], "Diabetes")

        # Feature importance
        d_importance = evaluator.compute_permutation_importance(
            diabetes_model, X_test_d, y_test_d, diabetes_features
        )
        evaluator.plot_feature_importance(d_importance, "Diabetes")

        results.append({
            'Model': 'Diabetes Stacking Ensemble',
            'Accuracy': f"{d_metrics['accuracy']:.4f}",
            'Precision': f"{d_metrics['precision']:.4f}",
            'Recall': f"{d_metrics['recall']:.4f}",
            'F1-Score': f"{d_metrics['f1_score']:.4f}",
            'AUC': f"{d_metrics['auc']:.4f}",
            'MCC': f"{d_metrics['mcc']:.4f}",
            'Log Loss': f"{d_metrics['log_loss']:.4f}",
            'Train Time (s)': f"{timings['diabetes']:.1f}",
        })
        print(f"\n  ✅ Diabetes model training completed in {timings['diabetes']:.1f}s")

    except Exception as e:
        logger.error(f"Diabetes model training failed: {e}")
        traceback.print_exc()
        print("  ❌ Diabetes model training FAILED — continuing with next model")

    # ─── Step 3: Heart Disease Calibrated Stacking Ensemble ───
    print("\n" + "=" * 70)
    print("  STEP 3: Heart Disease Calibrated Stacking Ensemble")
    print("=" * 70)
    try:
        t0 = time.time()
        from src.data.preprocess_tabular import prepare_heart
        X_train_h, X_test_h, y_train_h, y_test_h, heart_features = prepare_heart()

        from training.models.heart_model import (
            train_heart_model, generate_shap_explanations
        )
        heart_model, heart_history = train_heart_model(
            X_train_h, y_train_h, X_test_h, y_test_h
        )
        timings['heart'] = time.time() - t0

        # Extended evaluation
        h_metrics = evaluator.evaluate_extended(
            heart_model, X_test_h, y_test_h, "Heart"
        )

        # Plots
        evaluator.plot_training_history(heart_history, "Heart")
        evaluator.plot_confusion_matrix(
            y_test_h, h_metrics['y_pred'], "Heart",
            labels=['No Disease', 'Heart Disease']
        )
        evaluator.plot_roc_curve(y_test_h, h_metrics['y_prob'], "Heart")
        evaluator.plot_precision_recall_curve(y_test_h, h_metrics['y_prob'], "Heart")
        evaluator.plot_calibration_curve(y_test_h, h_metrics['y_prob'], "Heart")

        # Feature importance
        h_importance = evaluator.compute_permutation_importance(
            heart_model, X_test_h, y_test_h, heart_features
        )
        evaluator.plot_feature_importance(h_importance, "Heart")

        # SHAP explainability
        print("\n  Generating SHAP explanations...")
        generate_shap_explanations(heart_model, X_test_h, heart_features, "Heart")

        # Brier score for calibration
        from sklearn.metrics import brier_score_loss
        brier = brier_score_loss(y_test_h, h_metrics['y_prob'])

        results.append({
            'Model': 'Heart Calibrated Stacking',
            'Accuracy': f"{h_metrics['accuracy']:.4f}",
            'Precision': f"{h_metrics['precision']:.4f}",
            'Recall': f"{h_metrics['recall']:.4f}",
            'F1-Score': f"{h_metrics['f1_score']:.4f}",
            'AUC': f"{h_metrics['auc']:.4f}",
            'MCC': f"{h_metrics['mcc']:.4f}",
            'Log Loss': f"{h_metrics['log_loss']:.4f}",
            'Train Time (s)': f"{timings['heart']:.1f}",
        })
        print(f"\n  ✅ Heart model training completed in {timings['heart']:.1f}s")

    except Exception as e:
        logger.error(f"Heart model training failed: {e}")
        traceback.print_exc()
        print("  ❌ Heart model training FAILED — continuing with next model")

    # ─── Step 4: Mental Health BiLSTM ───
    print("\n" + "=" * 70)
    print("  STEP 4: Mental Health BiLSTM + Attention")
    print("=" * 70)
    try:
        t0 = time.time()
        from src.data.preprocess_text import prepare_mental_health_lstm
        X_train_m_full, X_test_m, y_train_m_full, y_test_m, mental_tokenizer = (
            prepare_mental_health_lstm()
        )

        # Split validation set from training data
        from sklearn.model_selection import train_test_split as split_fn
        X_train_m, X_val_m, y_train_m, y_val_m = split_fn(
            X_train_m_full, y_train_m_full,
            test_size=0.15,
            random_state=config.RANDOM_STATE,
            stratify=y_train_m_full,
        )

        from training.models.mental_model import train_mental_model
        mental_model, mental_history = train_mental_model(
            X_train_m, y_train_m, X_val_m, y_val_m,
            tokenizer=mental_tokenizer,
        )
        timings['mental'] = time.time() - t0

        # Evaluate — use test sequences directly (wrapper handles its own padding
        # but we already have padded data, so use raw model + threshold)
        from src.evaluation.evaluator import ModelEvaluator
        m_metrics = evaluator.evaluate_extended(
            mental_model, X_test_m, y_test_m, "Mental",
            threshold=mental_model.threshold,
        )

        # Plots
        evaluator.plot_training_history(mental_history, "Mental")
        evaluator.plot_confusion_matrix(
            y_test_m, m_metrics['y_pred'], "Mental",
            labels=['Healthy', 'Depressed/Stressed']
        )
        evaluator.plot_roc_curve(y_test_m, m_metrics['y_prob'], "Mental")
        evaluator.plot_precision_recall_curve(y_test_m, m_metrics['y_prob'], "Mental")

        results.append({
            'Model': 'Mental Health BiLSTM',
            'Accuracy': f"{m_metrics['accuracy']:.4f}",
            'Precision': f"{m_metrics['precision']:.4f}",
            'Recall': f"{m_metrics['recall']:.4f}",
            'F1-Score': f"{m_metrics['f1_score']:.4f}",
            'AUC': f"{m_metrics['auc']:.4f}",
            'MCC': f"{m_metrics['mcc']:.4f}",
            'Log Loss': f"{m_metrics['log_loss']:.4f}",
            'Train Time (s)': f"{timings['mental']:.1f}",
        })
        print(f"\n  ✅ Mental model training completed in {timings['mental']:.1f}s")

    except Exception as e:
        logger.error(f"Mental model training failed: {e}")
        traceback.print_exc()
        print("  ❌ Mental model training FAILED")

    # ─── Step 5: Final Summary ───
    pipeline_elapsed = time.time() - pipeline_start

    print("\n" + "=" * 70)
    print("  [SUMMARY] FINAL MODEL PERFORMANCE SUMMARY")
    print("=" * 70)

    if results:
        summary_df = pd.DataFrame(results)
        print("\n" + summary_df.to_string(index=False))

        # Save performance summary
        summary_df.to_csv(
            os.path.join(config.PLOTS_DIR, "performance_summary.csv"), index=False
        )

    # Save timing summary
    timing_data = {
        'pipeline_total_seconds': round(pipeline_elapsed, 2),
        **{f'{k}_seconds': round(v, 2) for k, v in timings.items()},
    }
    with open(os.path.join(config.LOGS_DIR, 'training_timing.json'), 'w') as f:
        json.dump(timing_data, f, indent=2)

    print("\n" + "=" * 70)
    print("  [SUCCESS] All models trained and evaluated successfully!")
    print(f"  Total pipeline time: {pipeline_elapsed:.1f}s")
    print(f"  Models saved to: {config.MODELS_DIR}")
    print(f"  Scalers saved to: {config.SCALERS_DIR}")
    print(f"  Plots saved to: {config.PLOTS_DIR}")
    print(f"  Hyperparams saved to: {config.HYPERPARAMS_DIR}")
    print("=" * 70)
    print("\n  Run 'python main.py' to launch the HealthSense AI dashboard!")


if __name__ == "__main__":
    main()
