"""
optuna_utils.py — Shared Optuna objective functions for gradient-boosted models.

Provides reusable Optuna objective functions for XGBoost, CatBoost, and LightGBM
hyperparameter optimization with Stratified K-Fold cross-validation.
"""

import os
import sys
import warnings
from typing import Any

import numpy as np
import optuna
from sklearn.model_selection import StratifiedKFold, cross_val_score

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
import config

# Silence Optuna info logs
optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings('ignore', category=UserWarning)


def optimize_xgboost(
    trial: optuna.Trial,
    X: np.ndarray,
    y: np.ndarray,
    n_folds: int = 5
) -> float:
    """
    Optuna objective for XGBoost hyperparameter tuning.

    Uses Stratified K-Fold CV with ROC-AUC scoring.

    Args:
        trial: Optuna trial instance.
        X: Feature array.
        y: Target array.
        n_folds: Number of CV folds.

    Returns:
        Mean cross-validated ROC-AUC score.
    """
    import xgboost as xgb
    from sklearn.utils.class_weight import compute_class_weight

    classes = np.unique(y)
    weights = compute_class_weight('balanced', classes=classes, y=y)
    class_weights = dict(zip(classes.astype(int), weights))
    scale_pos = class_weights.get(1, 1.0) / class_weights.get(0, 1.0)

    params = {
        'n_estimators': trial.suggest_int('xgb_n_estimators', 50, 500),
        'max_depth': trial.suggest_int('xgb_max_depth', 2, 8),
        'learning_rate': trial.suggest_float('xgb_learning_rate', 0.005, 0.3, log=True),
        'subsample': trial.suggest_float('xgb_subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('xgb_colsample_bytree', 0.5, 1.0),
        'min_child_weight': trial.suggest_int('xgb_min_child_weight', 1, 10),
        'gamma': trial.suggest_float('xgb_gamma', 0.0, 5.0),
        'reg_alpha': trial.suggest_float('xgb_reg_alpha', 1e-4, 10.0, log=True),
        'reg_lambda': trial.suggest_float('xgb_reg_lambda', 1e-4, 10.0, log=True),
        'scale_pos_weight': scale_pos,
        'objective': 'binary:logistic',
        'eval_metric': 'logloss',
        'use_label_encoder': False,
        'random_state': config.RANDOM_STATE,
        'verbosity': 0,
    }

    model = xgb.XGBClassifier(**params)
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=config.RANDOM_STATE)
    scores = cross_val_score(model, X, y, cv=cv, scoring='roc_auc', n_jobs=-1)
    return scores.mean()


def optimize_catboost(
    trial: optuna.Trial,
    X: np.ndarray,
    y: np.ndarray,
    n_folds: int = 5
) -> float:
    """
    Optuna objective for CatBoost hyperparameter tuning.

    Uses Stratified K-Fold CV with ROC-AUC scoring.

    Args:
        trial: Optuna trial instance.
        X: Feature array.
        y: Target array.
        n_folds: Number of CV folds.

    Returns:
        Mean cross-validated ROC-AUC score.
    """
    from catboost import CatBoostClassifier

    params = {
        'iterations': trial.suggest_int('cat_iterations', 50, 500),
        'depth': trial.suggest_int('cat_depth', 2, 8),
        'learning_rate': trial.suggest_float('cat_learning_rate', 0.005, 0.3, log=True),
        'l2_leaf_reg': trial.suggest_float('cat_l2_leaf_reg', 1e-4, 10.0, log=True),
        'bagging_temperature': trial.suggest_float('cat_bagging_temperature', 0.0, 10.0),
        'border_count': trial.suggest_int('cat_border_count', 32, 255),
        'auto_class_weights': 'Balanced',
        'random_seed': config.RANDOM_STATE,
        'verbose': 0,
        'allow_writing_files': False,
    }

    model = CatBoostClassifier(**params)
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=config.RANDOM_STATE)
    scores = cross_val_score(model, X, y, cv=cv, scoring='roc_auc', n_jobs=-1)
    return scores.mean()


def optimize_lightgbm(
    trial: optuna.Trial,
    X: np.ndarray,
    y: np.ndarray,
    n_folds: int = 5
) -> float:
    """
    Optuna objective for LightGBM hyperparameter tuning.

    Uses Stratified K-Fold CV with ROC-AUC scoring.

    Args:
        trial: Optuna trial instance.
        X: Feature array.
        y: Target array.
        n_folds: Number of CV folds.

    Returns:
        Mean cross-validated ROC-AUC score.
    """
    import lightgbm as lgb
    from sklearn.utils.class_weight import compute_class_weight

    classes = np.unique(y)
    weights = compute_class_weight('balanced', classes=classes, y=y)
    class_weights = dict(zip(classes.astype(int), weights))
    scale_pos = class_weights.get(1, 1.0) / class_weights.get(0, 1.0)

    params = {
        'n_estimators': trial.suggest_int('lgb_n_estimators', 50, 500),
        'max_depth': trial.suggest_int('lgb_max_depth', 2, 8),
        'learning_rate': trial.suggest_float('lgb_learning_rate', 0.005, 0.3, log=True),
        'num_leaves': trial.suggest_int('lgb_num_leaves', 8, 128),
        'subsample': trial.suggest_float('lgb_subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('lgb_colsample_bytree', 0.5, 1.0),
        'min_child_weight': trial.suggest_float('lgb_min_child_weight', 1e-4, 10.0, log=True),
        'reg_alpha': trial.suggest_float('lgb_reg_alpha', 1e-4, 10.0, log=True),
        'reg_lambda': trial.suggest_float('lgb_reg_lambda', 1e-4, 10.0, log=True),
        'scale_pos_weight': scale_pos,
        'objective': 'binary',
        'metric': 'binary_logloss',
        'random_state': config.RANDOM_STATE,
        'verbosity': -1,
    }

    model = lgb.LGBMClassifier(**params)
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=config.RANDOM_STATE)
    scores = cross_val_score(model, X, y, cv=cv, scoring='roc_auc', n_jobs=-1)
    return scores.mean()


def extract_best_params(study: optuna.Study, prefix: str) -> dict:
    """
    Extract best parameters for a specific model from an Optuna study.

    Strips the model prefix (e.g., 'xgb_', 'cat_', 'lgb_') from parameter
    names so they can be passed directly to the model constructor.

    Args:
        study: Completed Optuna study.
        prefix: Prefix to strip from parameter names (e.g., 'xgb_').

    Returns:
        Dictionary of cleaned parameter names to optimal values.
    """
    return {
        k.replace(prefix, ''): v
        for k, v in study.best_params.items()
        if k.startswith(prefix)
    }
