"""
diabetes_model.py — Stacking Ensemble model for Pima Indians Diabetes prediction.

Re-exports from training/models/diabetes_model.py for import compatibility.
"""

import os
import sys

# Ensure training/models is importable
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # noqa: E402, E501
from training.models.diabetes_model import build_stacking_ensemble, train_diabetes_model  # noqa: E402, E501

__all__ = ['build_stacking_ensemble', 'train_diabetes_model']
