"""
heart_model.py — Calibrated Stacking Ensemble for Heart Disease prediction.

Re-exports from training/models/heart_model.py for import compatibility.
"""

import os
import sys

# Ensure training/models is importable
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # noqa: E402, E501
from training.models.heart_model import build_calibrated_stacking_ensemble, train_heart_model  # noqa: E402, E501

__all__ = ['build_calibrated_stacking_ensemble', 'train_heart_model']
