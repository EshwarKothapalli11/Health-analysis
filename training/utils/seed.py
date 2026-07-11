"""
seed.py — Global seed utility for reproducible training.

Sets seeds for random, numpy, and optionally torch/tensorflow
to ensure deterministic results across runs.
"""

import os
import random
from typing import Optional

import numpy as np


def set_global_seed(seed: int = 42) -> None:
    """
    Set global random seeds for reproducibility across all frameworks.

    Sets seeds for:
    - Python's built-in `random` module
    - NumPy
    - TensorFlow (if installed)
    - PyTorch (if installed)
    - Environment variables for hash seed and CUDA determinism

    Args:
        seed: Integer seed value. Defaults to 42.
    """
    # Python built-in
    random.seed(seed)

    # NumPy
    np.random.seed(seed)

    # Environment variables
    os.environ['PYTHONHASHSEED'] = str(seed)

    # TensorFlow (optional)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass

    # PyTorch (optional)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass

    print(f"  [SEED] Global random seed set to {seed}")
