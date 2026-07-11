"""
explainability.py — Model explainability for HealthSense AI.

Provides gradient-based saliency for Keras models, built-in feature
importance for XGBoost models, SHAP explainability for tabular models,
attention-based token importance for DistilBERT, and influential token
extraction for LSTM.
"""

import os
import sys
from typing import Any

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
import config


def _is_keras_model(model: Any) -> bool:
    """Check if a model is a Keras model (vs XGBoost/sklearn)."""
    try:
        import tensorflow as tf
        return isinstance(model, tf.keras.Model)
    except ImportError:
        return False


def _is_distilbert_model(model: Any) -> bool:
    """Check if a model is a DistilBERT wrapper model."""
    return hasattr(model, 'predict_single') and hasattr(model, 'tokenizer')


def compute_gradient_saliency(
    model: Any, input_sample: np.ndarray
) -> np.ndarray:
    """
    Compute gradient saliency of model output with respect to input.

    Uses tf.GradientTape to compute the absolute gradient values,
    which indicate how sensitive the output is to each input feature.

    Args:
        model: Trained Keras model.
        input_sample: Single input sample as numpy array (1D or 2D with batch dim).

    Returns:
        np.ndarray: Absolute gradient values (saliency scores).
    """
    import tensorflow as tf

    if input_sample.ndim == 1:
        input_sample = input_sample.reshape(1, -1)

    input_tensor = tf.cast(input_sample, tf.float32)
    input_var = tf.Variable(input_tensor)

    with tf.GradientTape() as tape:
        tape.watch(input_var)
        prediction = model(input_var, training=False)

    gradients = tape.gradient(prediction, input_var)
    saliency = np.abs(gradients.numpy()).flatten()

    return saliency


def get_top_influential_features(
    model: Any,
    input_sample: np.ndarray,
    feature_names: list[str],
    top_n: int = 5
) -> list[dict]:
    """
    Get the top-N most influential features for a prediction.

    For Keras models: uses gradient saliency.
    For XGBoost models: uses built-in feature_importances_.

    Args:
        model: Trained model (Keras or XGBoost).
        input_sample: Single input sample.
        feature_names: List of feature names corresponding to input dimensions.
        top_n: Number of top features to return.

    Returns:
        List of dicts with 'feature' and 'score' keys, sorted by importance.
    """
    if _is_keras_model(model):
        # Gradient-based saliency for Keras
        saliency = compute_gradient_saliency(model, input_sample)
    else:
        # XGBoost: use built-in feature importances, handling calibration wrappers
        if hasattr(model, 'feature_importances_'):
            saliency = model.feature_importances_
        elif hasattr(model, 'calibrated_classifiers_'):
            importances = []
            for c in model.calibrated_classifiers_:
                estimator = getattr(c, 'base_estimator', getattr(c, 'estimator', None))
                if estimator is not None and hasattr(estimator, 'feature_importances_'):
                    importances.append(estimator.feature_importances_)
            if importances:
                saliency = np.mean(importances, axis=0)
            else:
                saliency = np.zeros(len(feature_names))
        else:
            saliency = np.zeros(len(feature_names))

    # Ensure we don't exceed available features
    n_features = min(len(saliency), len(feature_names))
    top_n = min(top_n, n_features)

    # Get top indices
    top_indices = np.argsort(saliency[:n_features])[::-1][:top_n]

    results = []
    for idx in top_indices:
        results.append({
            'feature': feature_names[idx],
            'score': float(saliency[idx])
        })

    return results


def get_top_influential_tokens(
    tokenizer: Any,
    text_sequence: np.ndarray | str,
    model: Any,
    top_n: int = 5
) -> list[str]:
    """
    Get the top-N most influential tokens for a text prediction.

    Routes to the appropriate method based on model type:
    - LSTM/Keras: gradient saliency against embedding weights
    - DistilBERT: attention-weight based importance

    Args:
        tokenizer: Fitted tokenizer (Keras or HuggingFace).
        text_sequence: Padded integer sequence (for LSTM) or raw text (for DistilBERT).
        model: Trained model (Keras LSTM or DistilBERT wrapper).
        top_n: Number of top tokens to return.

    Returns:
        List of top-N influential word strings.
    """
    if _is_distilbert_model(model):
        return _get_distilbert_token_importance(model, text_sequence, top_n)
    elif _is_keras_model(model):
        return _get_lstm_token_importance(tokenizer, text_sequence, model, top_n)
    else:
        return []


def _get_distilbert_token_importance(
    model: Any,
    text: str | np.ndarray,
    top_n: int = 5
) -> list[str]:
    """
    Get influential tokens using DistilBERT attention weights.

    Extracts attention from the last layer and averages across heads
    to determine which tokens the model focuses on most.

    Args:
        model: DistilBertMentalHealthModel wrapper.
        text: Raw text string.
        top_n: Number of top tokens to return.

    Returns:
        List of top-N influential word strings.
    """
    try:
        import torch

        if isinstance(text, np.ndarray):
            text = str(text.flatten()[0]) if text.size > 0 else ""
        if not isinstance(text, str) or len(text.strip()) < 2:
            return []

        tokenizer = model.tokenizer
        hf_model = model.model
        device = model.device

        # Tokenize
        encoding = tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=config.DISTILBERT_MAX_LEN,
            return_tensors='pt',
        )
        encoding = {k: v.to(device) for k, v in encoding.items()}

        # Get attention weights
        hf_model.eval()
        with torch.no_grad():
            outputs = hf_model(**encoding, output_attentions=True)

        # Last layer attention: shape (1, num_heads, seq_len, seq_len)
        last_attention = outputs.attentions[-1]

        # Average across heads: shape (1, seq_len, seq_len)
        avg_attention = last_attention.mean(dim=1)

        # CLS token attention to all other tokens: shape (seq_len,)
        cls_attention = avg_attention[0, 0, :].cpu().numpy()

        # Get tokens
        input_ids = encoding['input_ids'][0].cpu().numpy()
        tokens = tokenizer.convert_ids_to_tokens(input_ids)

        # Score each token (exclude special tokens)
        token_scores = []
        for i, (token, score) in enumerate(zip(tokens, cls_attention)):
            if token in ['[CLS]', '[SEP]', '[PAD]']:
                continue
            # Merge subword tokens
            clean_token = token.replace('##', '')
            if clean_token.strip():
                token_scores.append((clean_token, float(score)))

        # Sort by attention score descending
        token_scores.sort(key=lambda x: x[1], reverse=True)
        top_words = [word for word, score in token_scores[:top_n]]

        return top_words

    except Exception as e:
        print(f"  [WARN] DistilBERT token importance failed: {e}")
        return []


def _get_lstm_token_importance(
    tokenizer: Any,
    text_sequence: np.ndarray,
    model: Any,
    top_n: int = 5
) -> list[str]:
    """
    Get the top-N most influential tokens for an LSTM text prediction.

    Computes gradient saliency directly against the Embedding weights
    used in the prediction, making it robust to any model architecture.

    Args:
        tokenizer: Fitted Keras Tokenizer with index_word attribute.
        text_sequence: Padded integer sequence (1D or 2D with batch dim).
        model: Trained LSTM Keras model.
        top_n: Number of top tokens to return.

    Returns:
        List of top-N influential word strings.
    """
    import tensorflow as tf

    if text_sequence.ndim == 1:
        text_sequence = text_sequence.reshape(1, -1)

    input_tensor = tf.constant(text_sequence, dtype=tf.int32)

    # Get the embedding layer
    embedding_layer = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.Embedding):
            embedding_layer = layer
            break

    if embedding_layer is None:
        return []

    # Compute gradients with respect to the embedding matrix.
    with tf.GradientTape() as tape:
        prediction = model(input_tensor, training=False)

    all_grads = tape.gradient(prediction, model.trainable_variables)

    if not all_grads or all_grads[0] is None:
        return []

    # The embedding matrix is the first variable in trainable_variables
    gradients = all_grads[0]

    # Convert IndexedSlices to dense tensor if needed
    if isinstance(gradients, tf.IndexedSlices):
        gradients = tf.convert_to_tensor(gradients)

    # Compute absolute saliency for each unit in the vocabulary
    gradients_np = np.abs(gradients.numpy())
    vocab_saliency = np.sum(gradients_np, axis=-1)  # Shape: (vocab_size,)

    sequence = text_sequence.flatten()
    index_word = getattr(tokenizer, 'index_word', {})

    token_scores = []
    # Only score unique non-pad tokens present in the current input
    for token_id in set(sequence):
        if token_id == 0:  # Skip padding
            continue
        if hasattr(tokenizer, 'convert_ids_to_tokens'):
            word = tokenizer.convert_ids_to_tokens(int(token_id))
            if word in ['[CLS]', '[SEP]', '[PAD]']:
                continue
            word = word.replace('##', '')
        else:
            word = index_word.get(int(token_id), f'<UNK-{token_id}>')
        
        if token_id < len(vocab_saliency):
            token_scores.append((word, float(vocab_saliency[token_id])))

    # Sort by descending saliency
    token_scores.sort(key=lambda x: x[1], reverse=True)
    top_words = [word for word, score in token_scores[:top_n]]

    return top_words


def generate_shap_summary(
    model: Any,
    X: np.ndarray,
    feature_names: list[str],
    model_name: str = "Model"
) -> str | None:
    """
    Generate SHAP summary plot for a tabular model.

    Args:
        model: Trained model with predict_proba support.
        X: Feature array (samples to explain).
        feature_names: List of feature names.
        model_name: Name identifier for saved plot.

    Returns:
        File path of the saved plot, or None on failure.
    """
    try:
        import shap
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        os.makedirs(config.PLOTS_DIR, exist_ok=True)

        background_size = min(config.SHAP_BACKGROUND_SAMPLES, len(X))
        background = X[:background_size]

        explainer = shap.KernelExplainer(
            lambda x: model.predict_proba(x)[:, 1],
            background
        )
        shap_values = explainer.shap_values(X[:min(50, len(X))])

        plt.figure(figsize=(12, 8))
        shap.summary_plot(
            shap_values,
            X[:min(50, len(X))],
            feature_names=feature_names[:X.shape[1]],
            show=False,
            max_display=config.SHAP_MAX_DISPLAY,
        )
        plt.tight_layout()
        path = os.path.join(config.PLOTS_DIR, f'{model_name}_shap_summary.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  [SUCCESS] SHAP Summary Plot saved: {path}")
        return path
    except Exception as e:
        print(f"  [WARN] SHAP summary failed: {e}")
        return None


def generate_shap_waterfall(
    model: Any,
    X_single: np.ndarray,
    feature_names: list[str],
    model_name: str = "Model"
) -> str | None:
    """
    Generate SHAP waterfall plot for a single prediction.

    Args:
        model: Trained model with predict_proba support.
        X_single: Single sample feature array (1D or 2D).
        feature_names: List of feature names.
        model_name: Name identifier for saved plot.

    Returns:
        File path of the saved plot, or None on failure.
    """
    try:
        import shap
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        os.makedirs(config.PLOTS_DIR, exist_ok=True)

        if X_single.ndim == 1:
            X_single = X_single.reshape(1, -1)

        background_size = min(config.SHAP_BACKGROUND_SAMPLES, len(X_single))
        explainer = shap.KernelExplainer(
            lambda x: model.predict_proba(x)[:, 1],
            X_single[:background_size]
        )
        shap_values = explainer.shap_values(X_single[:1])

        explanation = shap.Explanation(
            values=shap_values[0],
            base_values=explainer.expected_value,
            feature_names=feature_names[:X_single.shape[1]],
        )

        plt.figure(figsize=(12, 8))
        shap.waterfall_plot(explanation, show=False, max_display=config.SHAP_MAX_DISPLAY)
        plt.tight_layout()
        path = os.path.join(config.PLOTS_DIR, f'{model_name}_shap_waterfall.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  [SUCCESS] SHAP Waterfall Plot saved: {path}")
        return path
    except Exception as e:
        print(f"  [WARN] SHAP waterfall failed: {e}")
        return None
