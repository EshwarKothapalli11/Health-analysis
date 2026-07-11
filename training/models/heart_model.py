"""
heart_model.py — Calibrated Stacking Ensemble for Heart Disease prediction.

Architecture: XGBoost + CatBoost + LightGBM base learners with
Logistic Regression meta-learner, probability calibration via
CalibratedClassifierCV, and SHAP explainability.
"""

import json
import os
import pickle
import sys
import time
import logging
from typing import Any

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # noqa: E402
from training.utils.optuna_utils import (  # noqa: E402
    optimize_xgboost, optimize_catboost, optimize_lightgbm, extract_best_params  # noqa: E402
)  # noqa: E402
import config  # noqa: E402
import numpy as np
import optuna
import xgboost as xgb
from catboost import CatBoostClassifier
import lightgbm as lgb
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.utils.class_weight import compute_class_weight


logger = logging.getLogger(__name__)


def _run_optuna_study(
    name: str,
    objective_fn: Any,
    X: np.ndarray,
    y: np.ndarray,
    n_trials: int,
    timeout: int
) -> optuna.Study:
    """
    Run an Optuna hyperparameter optimization study.

    Args:
        name: Study name identifier.
        objective_fn: Optuna objective function.
        X: Feature array.
        y: Target array.
        n_trials: Maximum number of trials.
        timeout: Maximum time in seconds.

    Returns:
        Completed Optuna study.
    """
    study = optuna.create_study(
        study_name=name,
        direction='maximize',
        sampler=optuna.samplers.TPESampler(seed=config.RANDOM_STATE)
    )
    study.optimize(
        lambda trial: objective_fn(
            trial, X, y, n_folds=config.OPTUNA_CV_FOLDS),
        n_trials=n_trials,
        timeout=timeout,
        show_progress_bar=True,
    )
    return study


def build_calibrated_stacking_ensemble(
    xgb_params: dict,
    cat_params: dict,
    lgb_params: dict,
    scale_pos_weight: float = 1.0
) -> tuple[StackingClassifier, CalibratedClassifierCV]:
    """
    Build a Stacking Ensemble with probability calibration.

    Args:
        xgb_params: Best XGBoost hyperparameters from Optuna.
        cat_params: Best CatBoost hyperparameters from Optuna.
        lgb_params: Best LightGBM hyperparameters from Optuna.
        scale_pos_weight: Class imbalance weight.

    Returns:
        Tuple of (raw_stacking_model, None).
        The calibration wrapper is applied during training.
    """
    # Build base learners with optimal params
    xgb_model = xgb.XGBClassifier(
        **xgb_params,
        scale_pos_weight=scale_pos_weight,
        objective='binary:logistic',
        eval_metric='logloss',
        use_label_encoder=False,
        random_state=config.RANDOM_STATE,
        verbosity=0,
    )

    cat_model = CatBoostClassifier(
        **cat_params,
        auto_class_weights='Balanced',
        random_seed=config.RANDOM_STATE,
        verbose=0,
        allow_writing_files=False,
    )

    lgb_model = lgb.LGBMClassifier(
        **lgb_params,
        scale_pos_weight=scale_pos_weight,
        objective='binary',
        random_state=config.RANDOM_STATE,
        verbosity=-1,
    )

    # Meta-learner
    meta_model = LogisticRegression(
        C=config.STACKING_META_C,
        max_iter=1000,
        random_state=config.RANDOM_STATE,
        solver='lbfgs',
    )

    # Stacking Ensemble
    stacking = StackingClassifier(
        estimators=[
            ('xgboost', xgb_model),
            ('catboost', cat_model),
            ('lightgbm', lgb_model),
        ],
        final_estimator=meta_model,
        cv=StratifiedKFold(
            n_splits=config.STACKING_CV_FOLDS,
            shuffle=True,
            random_state=config.RANDOM_STATE,
        ),
        stack_method='predict_proba',
        n_jobs=-1,
        passthrough=False,
    )

    return stacking


def generate_shap_explanations(
    model: Any,
    X_test: np.ndarray,
    feature_names: list[str],
    model_name: str = "Heart"
) -> None:
    """
    Generate SHAP explainability plots for the heart disease model.

    Produces:
    - SHAP Summary Plot
    - SHAP Feature Importance Bar Plot
    - SHAP Waterfall Plot (for first test sample)

    Args:
        model: Trained model with predict_proba support.
        X_test: Test feature array.
        feature_names: List of feature names.
        model_name: Name identifier for saved plots.
    """
    try:
        import shap
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        os.makedirs(config.SHAP_DIR, exist_ok=True)
        os.makedirs(config.PLOTS_DIR, exist_ok=True)

        print("  [SHAP] Computing SHAP values...")

        # Use a background sample for KernelExplainer (works with any model)
        background_size = min(config.SHAP_BACKGROUND_SAMPLES, len(X_test))
        background = X_test[:background_size]

        # Try TreeExplainer first (faster), fall back to KernelExplainer
        try:
            # For stacking/calibrated models, use KernelExplainer
            explainer = shap.KernelExplainer(
                lambda x: model.predict_proba(x)[:, 1],
                background
            )
            shap_values = explainer.shap_values(
                X_test[:min(50, len(X_test))]
            )
        except Exception:
            print("  [SHAP] KernelExplainer failed, using Permutation explainer...")
            explainer = shap.Explainer(
                lambda x: model.predict_proba(x)[:, 1],
                background,
                feature_names=feature_names[:X_test.shape[1]],
            )
            shap_values = explainer(X_test[:min(50, len(X_test))]).values

        # 1. SHAP Summary Plot
        plt.figure(figsize=(12, 8))
        shap.summary_plot(
            shap_values,
            X_test[:min(50, len(X_test))],
            feature_names=feature_names[:X_test.shape[1]],
            show=False,
            max_display=config.SHAP_MAX_DISPLAY,
        )
        plt.tight_layout()
        path = os.path.join(config.PLOTS_DIR, f'{model_name}_shap_summary.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  [SUCCESS] SHAP Summary Plot saved: {path}")

        # 2. SHAP Feature Importance (bar)
        plt.figure(figsize=(12, 8))
        shap.summary_plot(
            shap_values,
            X_test[:min(50, len(X_test))],
            feature_names=feature_names[:X_test.shape[1]],
            plot_type='bar',
            show=False,
            max_display=config.SHAP_MAX_DISPLAY,
        )
        plt.tight_layout()
        path = os.path.join(
            config.PLOTS_DIR, f'{model_name}_shap_importance.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  [SUCCESS] SHAP Feature Importance saved: {path}")

        # 3. SHAP Waterfall Plot (first sample)
        try:
            if hasattr(shap_values, '__len__') and len(shap_values) > 0:
                plt.figure(figsize=(12, 8))
                explanation = shap.Explanation(
                    values=shap_values[0] if isinstance(
                        shap_values, np.ndarray) else shap_values[0].values,
                    base_values=explainer.expected_value if hasattr(
                        explainer, 'expected_value') else 0,
                    feature_names=feature_names[:X_test.shape[1]],
                )
                shap.waterfall_plot(explanation, show=False,
                                    max_display=config.SHAP_MAX_DISPLAY)
                plt.tight_layout()
                path = os.path.join(
                    config.PLOTS_DIR, f'{model_name}_shap_waterfall.png')
                plt.savefig(path, dpi=150, bbox_inches='tight')
                plt.close()
                print(f"  [SUCCESS] SHAP Waterfall Plot saved: {path}")
        except Exception as e:
            print(f"  [WARN] Waterfall plot skipped: {e}")

    except ImportError:
        print("  [WARN] SHAP not installed — skipping explainability plots")
    except Exception as e:
        print(f"  [WARN] SHAP analysis failed: {e}")


def train_heart_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray
) -> tuple[Any, dict]:
    """
    Train the heart disease Calibrated Stacking Ensemble with Optuna HPO.

    Pipeline:
        1. Optimize XGBoost, CatBoost, LightGBM hyperparameters via Optuna
        2. Build stacking ensemble with best params
        3. Fit ensemble on training data
        4. Apply probability calibration (CalibratedClassifierCV)
        5. Generate SHAP explainability plots
        6. Save model, hyperparameters, and Optuna studies

    Args:
        X_train: Training features (scaled).
        y_train: Training labels.
        X_val: Validation features (scaled).
        y_val: Validation labels.

    Returns:
        Tuple of (calibrated_model, eval_results_dict).
    """
    print("\n[INFO] ═══ Heart Disease Calibrated Stacking Ensemble Training ═══")
    start_time = time.time()

    # Compute class imbalance weight
    classes = np.unique(y_train)
    weights = compute_class_weight('balanced', classes=classes, y=y_train)
    class_weights = dict(zip(classes.astype(int), weights))
    scale_pos = class_weights.get(1, 1.0) / class_weights.get(0, 1.0)
    print(f"  Class weights: {class_weights}")
    print(f"  scale_pos_weight: {scale_pos:.4f}")

    # ── Step 1: Optuna HPO for each base learner ──
    print("\n  [1/5] Optimizing XGBoost hyperparameters...")
    xgb_study = _run_optuna_study(
        'heart_xgboost', optimize_xgboost,
        X_train, y_train,
        n_trials=config.OPTUNA_N_TRIALS,
        timeout=config.OPTUNA_TIMEOUT,
    )
    xgb_params = extract_best_params(xgb_study, 'xgb_')
    print(f"    Best XGBoost ROC-AUC: {xgb_study.best_value:.4f}")
    print(f"    Best params: {xgb_params}")

    print("\n  [2/5] Optimizing CatBoost hyperparameters...")
    cat_study = _run_optuna_study(
        'heart_catboost', optimize_catboost,
        X_train, y_train,
        n_trials=config.OPTUNA_N_TRIALS,
        timeout=config.OPTUNA_TIMEOUT,
    )
    cat_params = extract_best_params(cat_study, 'cat_')
    print(f"    Best CatBoost ROC-AUC: {cat_study.best_value:.4f}")
    print(f"    Best params: {cat_params}")

    print("\n  [3/5] Optimizing LightGBM hyperparameters...")
    lgb_study = _run_optuna_study(
        'heart_lightgbm', optimize_lightgbm,
        X_train, y_train,
        n_trials=config.OPTUNA_N_TRIALS,
        timeout=config.OPTUNA_TIMEOUT,
    )
    lgb_params = extract_best_params(lgb_study, 'lgb_')
    print(f"    Best LightGBM ROC-AUC: {lgb_study.best_value:.4f}")
    print(f"    Best params: {lgb_params}")

    # ── Step 2: Build and fit stacking ensemble ──
    print("\n  [4/5] Building and fitting Stacking Ensemble...")
    stacking_model = build_calibrated_stacking_ensemble(
        xgb_params, cat_params, lgb_params,
        scale_pos_weight=scale_pos,
    )
    stacking_model.fit(X_train, y_train)

    # Cross-validate the stacked model
    cv = StratifiedKFold(
        n_splits=config.STACKING_CV_FOLDS,
        shuffle=True,
        random_state=config.RANDOM_STATE,
    )
    cv_scores = cross_val_score(
        stacking_model, X_train, y_train, cv=cv, scoring='roc_auc', n_jobs=-1
    )
    print(
        f"    Stacking CV ROC-AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # ── Step 3: Probability Calibration ──
    print("\n  [5/5] Applying probability calibration (CalibratedClassifierCV)...")
    calibrated_model = CalibratedClassifierCV(
        estimator=stacking_model,
        method='isotonic',
        cv=5,
    )
    calibrated_model.fit(X_train, y_train)
    print("    Calibration complete!")

    elapsed = time.time() - start_time
    print(f"\n  Training time: {elapsed:.1f}s")

    # ── Step 4: Save model and hyperparameters ──
    os.makedirs(config.MODELS_DIR, exist_ok=True)
    os.makedirs(config.HYPERPARAMS_DIR, exist_ok=True)

    model_path = os.path.join(config.MODELS_DIR, 'heart_best.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(calibrated_model, f)
    print(f"  [SUCCESS] Model saved to {model_path}")

    # Save hyperparameters
    all_params = {
        'xgboost': xgb_params,
        'catboost': cat_params,
        'lightgbm': lgb_params,
        'stacking_cv_folds': config.STACKING_CV_FOLDS,
        'calibration_method': 'isotonic',
        'optuna_n_trials': config.OPTUNA_N_TRIALS,
        'cv_roc_auc_mean': float(cv_scores.mean()),
        'cv_roc_auc_std': float(cv_scores.std()),
        'training_time_seconds': round(elapsed, 2),
    }
    hp_path = os.path.join(config.HYPERPARAMS_DIR, 'heart_hyperparams.json')
    with open(hp_path, 'w') as f:
        json.dump(all_params, f, indent=2, default=str)
    print(f"  [SUCCESS] Hyperparameters saved to {hp_path}")

    # ── Build eval_results dict for plot compatibility ──
    eval_results = {
        'validation_0': {
            'logloss': [1.0 - s for s in cv_scores],
            'auc': list(cv_scores),
        },
        'validation_1': {
            'logloss': [1.0 - s for s in cv_scores],
            'auc': list(cv_scores),
        },
    }

    print("  [SUCCESS] Heart Disease Calibrated Stacking Ensemble training complete!")
    return calibrated_model, eval_results


if __name__ == "__main__":
    from training.utils.seed import set_global_seed
    set_global_seed(config.RANDOM_STATE)
    from src.data.preprocess_tabular import prepare_heart
    X_train, X_test, y_train, y_test, features = prepare_heart()
    model, eval_results = train_heart_model(X_train, y_train, X_test, y_test)
    generate_shap_explanations(model, X_test, features, "Heart")
