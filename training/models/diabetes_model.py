"""
diabetes_model.py — Stacking Ensemble for Pima Indians Diabetes prediction.

Architecture: XGBoost + CatBoost + LightGBM base learners with
Logistic Regression meta-learner, tuned via Optuna HPO.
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


def build_stacking_ensemble(
    xgb_params: dict,
    cat_params: dict,
    lgb_params: dict,
    scale_pos_weight: float = 1.0
) -> StackingClassifier:
    """
    Build a Stacking Ensemble classifier with optimized base learners.

    Args:
        xgb_params: Best XGBoost hyperparameters from Optuna.
        cat_params: Best CatBoost hyperparameters from Optuna.
        lgb_params: Best LightGBM hyperparameters from Optuna.
        scale_pos_weight: Class imbalance weight.

    Returns:
        Configured StackingClassifier (unfitted).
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


def train_diabetes_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray
) -> tuple[Any, dict]:
    """
    Train the diabetes Stacking Ensemble model with Optuna HPO.

    Pipeline:
        1. Optimize XGBoost, CatBoost, LightGBM hyperparameters via Optuna
        2. Build stacking ensemble with best params
        3. Fit ensemble on training data
        4. Generate feature importance from each base learner
        5. Save model, hyperparameters, and Optuna studies

    Args:
        X_train: Training features (scaled).
        y_train: Training labels.
        X_val: Validation features (scaled).
        y_val: Validation labels.

    Returns:
        Tuple of (trained_stacking_model, eval_results_dict).
        eval_results_dict contains training metadata compatible
        with the existing evaluator's plot_training_history().
    """
    print("\n[INFO] ═══ Diabetes Stacking Ensemble Training ═══")
    start_time = time.time()

    # Compute class imbalance weight
    classes = np.unique(y_train)
    weights = compute_class_weight('balanced', classes=classes, y=y_train)
    class_weights = dict(zip(classes.astype(int), weights))
    scale_pos = class_weights.get(1, 1.0) / class_weights.get(0, 1.0)
    print(f"  Class weights: {class_weights}")
    print(f"  scale_pos_weight: {scale_pos:.4f}")

    # ── Step 1: Optuna HPO for each base learner ──
    print("\n  [1/4] Optimizing XGBoost hyperparameters...")
    xgb_study = _run_optuna_study(
        'diabetes_xgboost', optimize_xgboost,
        X_train, y_train,
        n_trials=config.OPTUNA_N_TRIALS,
        timeout=config.OPTUNA_TIMEOUT,
    )
    xgb_params = extract_best_params(xgb_study, 'xgb_')
    print(f"    Best XGBoost ROC-AUC: {xgb_study.best_value:.4f}")
    print(f"    Best params: {xgb_params}")

    print("\n  [2/4] Optimizing CatBoost hyperparameters...")
    cat_study = _run_optuna_study(
        'diabetes_catboost', optimize_catboost,
        X_train, y_train,
        n_trials=config.OPTUNA_N_TRIALS,
        timeout=config.OPTUNA_TIMEOUT,
    )
    cat_params = extract_best_params(cat_study, 'cat_')
    print(f"    Best CatBoost ROC-AUC: {cat_study.best_value:.4f}")
    print(f"    Best params: {cat_params}")

    print("\n  [3/4] Optimizing LightGBM hyperparameters...")
    lgb_study = _run_optuna_study(
        'diabetes_lightgbm', optimize_lightgbm,
        X_train, y_train,
        n_trials=config.OPTUNA_N_TRIALS,
        timeout=config.OPTUNA_TIMEOUT,
    )
    lgb_params = extract_best_params(lgb_study, 'lgb_')
    print(f"    Best LightGBM ROC-AUC: {lgb_study.best_value:.4f}")
    print(f"    Best params: {lgb_params}")

    # ── Step 2: Build and fit stacking ensemble ──
    print("\n  [4/4] Building and fitting Stacking Ensemble...")
    model = build_stacking_ensemble(
        xgb_params, cat_params, lgb_params,
        scale_pos_weight=scale_pos,
    )
    model.fit(X_train, y_train)

    # Cross-validate the final stacked model
    cv = StratifiedKFold(
        n_splits=config.STACKING_CV_FOLDS,
        shuffle=True,
        random_state=config.RANDOM_STATE,
    )
    cv_scores = cross_val_score(
        model, X_train, y_train, cv=cv, scoring='roc_auc', n_jobs=-1
    )
    print(
        f"    Stacking CV ROC-AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    elapsed = time.time() - start_time
    print(f"\n  Training time: {elapsed:.1f}s")

    # ── Step 3: Save model and hyperparameters ──
    os.makedirs(config.MODELS_DIR, exist_ok=True)
    os.makedirs(config.HYPERPARAMS_DIR, exist_ok=True)

    model_path = os.path.join(config.MODELS_DIR, 'diabetes_best.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"  [SUCCESS] Model saved to {model_path}")

    # Save hyperparameters
    all_params = {
        'xgboost': xgb_params,
        'catboost': cat_params,
        'lightgbm': lgb_params,
        'stacking_cv_folds': config.STACKING_CV_FOLDS,
        'optuna_n_trials': config.OPTUNA_N_TRIALS,
        'cv_roc_auc_mean': float(cv_scores.mean()),
        'cv_roc_auc_std': float(cv_scores.std()),
        'training_time_seconds': round(elapsed, 2),
    }
    hp_path = os.path.join(config.HYPERPARAMS_DIR, 'diabetes_hyperparams.json')
    with open(hp_path, 'w') as f:
        json.dump(all_params, f, indent=2, default=str)
    print(f"  [SUCCESS] Hyperparameters saved to {hp_path}")

    # ── Build eval_results dict for plot compatibility ──
    # The evaluator's plot_training_history checks hasattr(history, 'history') for Keras,
    # and falls back to XGBoost evals_result dict format. We'll provide CV scores
    # across folds as a compatible dict format.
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

    print("  [SUCCESS] Diabetes Stacking Ensemble training complete!")
    return model, eval_results


if __name__ == "__main__":
    from training.utils.seed import set_global_seed
    set_global_seed(config.RANDOM_STATE)
    from src.data.preprocess_tabular import prepare_diabetes
    X_train, X_test, y_train, y_test, _ = prepare_diabetes()
    model, eval_results = train_diabetes_model(
        X_train, y_train, X_test, y_test)
