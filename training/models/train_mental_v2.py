"""
train_mental_v2.py — Standalone mental health model training script.

Delegates to the main training pipeline in training/models/mental_model.py.
Kept for backward compatibility.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from training.models.mental_model import train_mental_model_standalone


def main() -> None:
    """Run the standalone mental health model training."""
    train_mental_model_standalone()


if __name__ == "__main__":
    main()
