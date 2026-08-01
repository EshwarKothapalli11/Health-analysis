"""
mental_model.py — Bidirectional LSTM model for Mental Health text classification.

Architecture: BiLSTM + Attention + BatchNormalization with optimized
hyperparameters, EarlyStopping, ReduceLROnPlateau, ModelCheckpoint,
class weights, and threshold optimization for the Distressed class.
"""

import json
import os
import sys
import time
import logging
import pickle
from typing import Any, Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
import config

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════
# Custom Attention Layer
# ═══════════════════════════════════════════════════════════

import tensorflow as tf
from tensorflow.keras.layers import Layer


class Attention(Layer):
    """
    Additive (Bahdanau-style) attention layer for sequence models.

    Computes attention weights over the temporal dimension and returns
    a weighted sum of the input sequence.
    """

    def __init__(self, **kwargs: Any) -> None:
        """Initialize Attention layer."""
        super(Attention, self).__init__(**kwargs)

    def build(self, input_shape: tf.TensorShape) -> None:
        """Build attention weights."""
        self.W = self.add_weight(
            name='attention_weight',
            shape=(input_shape[-1], 1),
            initializer='glorot_uniform',
            trainable=True
        )
        self.b = self.add_weight(
            name='attention_bias',
            shape=(input_shape[1], 1),
            initializer='zeros',
            trainable=True
        )
        super(Attention, self).build(input_shape)

    def call(self, x: tf.Tensor) -> tf.Tensor:
        """Compute attention-weighted sum."""
        e = tf.nn.tanh(tf.tensordot(x, self.W, axes=1) + self.b)
        a = tf.nn.softmax(e, axis=1)
        output = x * a
        return tf.reduce_sum(output, axis=1)

    def get_config(self) -> dict:
        """Return layer config for serialization."""
        return super(Attention, self).get_config()


# ═══════════════════════════════════════════════════════════
# LSTM Wrapper (sklearn-compatible interface)
# ═══════════════════════════════════════════════════════════

class LSTMMentalHealthModel:
    """
    Wrapper around a Keras BiLSTM model for mental health classification.

    Provides a scikit-learn-compatible interface (predict, predict_proba)
    for seamless integration with the existing HealthSense AI pipeline.
    Handles preprocessing internally for inference consistency.
    """

    def __init__(
        self,
        model: Any = None,
        tokenizer: Any = None,
        threshold: float = 0.5,
    ) -> None:
        """
        Initialize the LSTM wrapper.

        Args:
            model: Trained Keras LSTM model.
            tokenizer: Fitted Keras Tokenizer.
            threshold: Classification threshold (optimized on validation set).
        """
        self.model = model
        self.tokenizer = tokenizer
        self.threshold = threshold

    def predict_proba(self, texts: list[str] | np.ndarray) -> np.ndarray:
        """
        Predict class probabilities for a list of texts.

        Args:
            texts: List of text strings or numpy array of texts.

        Returns:
            np.ndarray of shape (n_samples, 2) with [P(healthy), P(distressed)].
        """
        from src.data.preprocess_text import clean_text_lstm, texts_to_padded

        if isinstance(texts, np.ndarray):
            texts = texts.tolist()
        if isinstance(texts, str):
            texts = [texts]

        # Preprocess
        cleaned = [clean_text_lstm(t) for t in texts]
        try:
            maxlen = self.model.input_shape[1]
            if maxlen is None:
                maxlen = config.MENTAL_MAX_SEQ_LEN
        except Exception:
            maxlen = config.MENTAL_MAX_SEQ_LEN
        padded = texts_to_padded(cleaned, self.tokenizer, maxlen=maxlen)

        # Predict
        probs_pos = self.model.predict(padded, verbose=0).flatten()
        probs_neg = 1.0 - probs_pos
        return np.column_stack([probs_neg, probs_pos])

    def predict(self, texts: list[str] | np.ndarray) -> np.ndarray:
        """
        Predict class labels for a list of texts.

        Args:
            texts: List of text strings.

        Returns:
            np.ndarray of predicted labels (0 or 1).
        """
        probs = self.predict_proba(texts)
        return (probs[:, 1] >= self.threshold).astype(int)

    def predict_single(self, text: str) -> tuple[float, str]:
        """
        Predict a single text with confidence score.

        Args:
            text: Input text string.

        Returns:
            Tuple of (probability_of_distressed, status_string).
        """
        probs = self.predict_proba([text])[0]
        prob_distressed = float(probs[1])
        status = "Depressed/Stressed" if prob_distressed >= self.threshold else "Healthy"
        return prob_distressed, status

    def save(self, model_path: str, tokenizer_path: str, threshold_path: str) -> None:
        """
        Save model, tokenizer, and threshold.

        Args:
            model_path: Path to save .h5 model.
            tokenizer_path: Path to save .pkl tokenizer.
            threshold_path: Path to save .json threshold.
        """
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        self.model.save(model_path)
        with open(tokenizer_path, 'wb') as f:
            pickle.dump(self.tokenizer, f)
        with open(threshold_path, 'w') as f:
            json.dump({"optimal_threshold": float(self.threshold)}, f)
        print(f"  [SUCCESS] Model saved to {model_path}")
        print(f"  [SUCCESS] Tokenizer saved to {tokenizer_path}")
        print(f"  [SUCCESS] Threshold saved to {threshold_path}")

    @classmethod
    def load(
        cls,
        model_path: str,
        tokenizer_path: str,
        threshold_path: str = None,
    ) -> 'LSTMMentalHealthModel':
        """
        Load a saved model, tokenizer, and threshold.

        Args:
            model_path: Path to .keras or .h5 model file.
            tokenizer_path: Path to .pkl tokenizer file.
            threshold_path: Path to .json threshold file (optional).

        Returns:
            Loaded LSTMMentalHealthModel instance.
        """
        model = tf.keras.models.load_model(
            model_path,
            custom_objects={'Attention': Attention},
            compile=False
        )

        with open(tokenizer_path, 'rb') as f:
            tokenizer = pickle.load(f)

        threshold = 0.5
        if threshold_path and os.path.exists(threshold_path):
            with open(threshold_path, 'r') as f:
                data = json.load(f)
                threshold = data.get('optimal_threshold', 0.5)

        return cls(model=model, tokenizer=tokenizer, threshold=threshold)


# ═══════════════════════════════════════════════════════════
# Model Builder
# ═══════════════════════════════════════════════════════════

def build_mental_model(
    vocab_size: int = None,
    embedding_dim: int = None,
    maxlen: int = None,
    lstm_units: int = None,
    dense_units: int = None,
    dropout_rate: float = None,
) -> tf.keras.Model:
    """
    Build a Bidirectional LSTM model for mental health text classification.

    Architecture:
      Embedding → SpatialDropout1D → Bidirectional(LSTM) →
      Attention → BatchNormalization → Dense → Dropout → Dense(sigmoid)

    Args:
        vocab_size: Vocabulary size for embedding layer.
        embedding_dim: Embedding vector dimension.
        maxlen: Maximum sequence length.
        lstm_units: Number of LSTM units per direction.
        dense_units: Number of units in the dense projection layer.
        dropout_rate: Dropout rate.

    Returns:
        Compiled Keras Model.
    """
    from tensorflow.keras.layers import (
        Input, Embedding, Dense, Dropout, SpatialDropout1D,
        Bidirectional, LSTM, BatchNormalization
    )
    from tensorflow.keras.models import Model

    # Use config defaults if not specified
    if vocab_size is None:
        vocab_size = config.MENTAL_VOCAB_SIZE
    if embedding_dim is None:
        embedding_dim = config.MENTAL_EMBEDDING_DIM
    if maxlen is None:
        maxlen = config.MENTAL_MAX_SEQ_LEN
    if lstm_units is None:
        lstm_units = config.MENTAL_LSTM_UNITS
    if dense_units is None:
        dense_units = config.MENTAL_DENSE_UNITS
    if dropout_rate is None:
        dropout_rate = config.MENTAL_DROPOUT

    inputs = Input(shape=(maxlen,), name='text_input')

    # Embedding + spatial dropout
    x = Embedding(vocab_size, embedding_dim, name='embedding')(inputs)
    x = SpatialDropout1D(dropout_rate)(x)

    # Bidirectional LSTM
    x = Bidirectional(
        LSTM(lstm_units, return_sequences=True,
             dropout=dropout_rate, recurrent_dropout=0.1),
        name='bilstm'
    )(x)

    # Attention mechanism
    x = Attention(name='attention')(x)

    # Batch normalization
    x = BatchNormalization(name='batch_norm')(x)

    # Dense projection
    x = Dense(dense_units, activation='relu', name='dense_proj')(x)
    x = Dropout(dropout_rate, name='dense_dropout')(x)

    # Output
    outputs = Dense(1, activation='sigmoid', name='mental_output')(x)

    model = Model(inputs, outputs, name='MentalHealthBiLSTM')
    return model


# ═══════════════════════════════════════════════════════════
# Threshold Optimization
# ═══════════════════════════════════════════════════════════

def optimize_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> tuple[float, dict]:
    """
    Find the threshold that maximizes Recall and F1 for the distressed class.

    Uses a scoring formula: 5 * Recall + F1, with a constraint that
    specificity must be >= 0.3 to avoid predicting all positives.

    Args:
        y_true: True binary labels.
        y_prob: Predicted probabilities for the positive class.

    Returns:
        Tuple of (optimal_threshold, metrics_dict).
    """
    from sklearn.metrics import recall_score, f1_score, confusion_matrix

    thresholds = np.arange(0.10, 0.90, 0.01)
    best_t = 0.5
    best_score = 0
    best_metrics = {}

    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        rec = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)

        cm = confusion_matrix(y_true, y_pred)
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            spec = tn / (tn + fp) if (tn + fp) > 0 else 0
        else:
            spec = 0

        # Constrain specificity to avoid trivial all-positive predictions
        if spec > 0.3:
            score = (rec * 5.0) + f1
            if score > best_score:
                best_score = score
                best_t = float(t)
                best_metrics = {
                    'Recall': float(rec),
                    'F1': float(f1),
                    'Specificity': float(spec),
                }

    return best_t, best_metrics


# ═══════════════════════════════════════════════════════════
# Training Pipeline
# ═══════════════════════════════════════════════════════════

def train_mental_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    tokenizer: Any = None,
) -> tuple[LSTMMentalHealthModel, Any]:
    """
    Train and optimize a Bidirectional LSTM for mental health classification.

    Implements:
      - Hyperparameter sweep over 3 configurations
      - EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
      - Class weight balancing
      - Threshold optimization on validation set
      - Best model selection based on validation AUC

    Args:
        X_train: Padded training sequences.
        y_train: Training labels.
        X_val: Padded validation sequences.
        y_val: Validation labels.
        tokenizer: Fitted Keras Tokenizer (for wrapper).

    Returns:
        Tuple of (LSTMMentalHealthModel wrapper, Keras History object).
    """
    from sklearn.utils.class_weight import compute_class_weight
    from sklearn.metrics import roc_auc_score

    print("\n[INFO] === Mental Health BiLSTM Training ===")
    start_time = time.time()

    maxlen = X_train.shape[1]

    # Determine vocab size from tokenizer
    if tokenizer is not None:
        actual_vocab = min(len(tokenizer.word_index) + 1, config.MENTAL_VOCAB_SIZE)
    else:
        actual_vocab = config.MENTAL_VOCAB_SIZE

    # Compute class weights
    classes = np.unique(y_train)
    weights = compute_class_weight('balanced', classes=classes, y=y_train)
    class_weights = dict(enumerate(weights))
    print(f"  Class weights: {class_weights}")

    # ── Hyperparameter Configurations ──
    hp_configs = [
        {
            'name': 'Optimal_BiLSTM',
            'embedding_dim': 128,
            'lstm_units': 64,
            'dense_units': 64,
            'dropout': 0.4,
            'lr': 1e-3,
            'batch_size': 256,
        }
    ]

    best_val_auc = 0.0
    best_model = None
    best_hp = None
    best_history = None
    best_h5_path = os.path.join(config.MODELS_DIR, "mental_best.h5")
    os.makedirs(config.MODELS_DIR, exist_ok=True)

    print(f"\n  Training {len(hp_configs)} configurations, up to {config.MENTAL_EPOCHS} epochs each...")
    print(f"  Vocab: {actual_vocab}, MaxLen: {maxlen}")

    for idx, hp in enumerate(hp_configs):
        print(f"\n  --- Trial {idx+1}/{len(hp_configs)}: {hp['name']} ---")
        print(f"     emb={hp['embedding_dim']}, lstm={hp['lstm_units']}, "
              f"dense={hp['dense_units']}, drop={hp['dropout']}, "
              f"lr={hp['lr']}, batch={hp['batch_size']}")

        # Build model
        model = build_mental_model(
            vocab_size=actual_vocab,
            embedding_dim=hp['embedding_dim'],
            maxlen=maxlen,
            lstm_units=hp['lstm_units'],
            dense_units=hp['dense_units'],
            dropout_rate=hp['dropout'],
        )

        optimizer = tf.keras.optimizers.Adam(learning_rate=hp['lr'])
        model.compile(
            loss='binary_crossentropy',
            optimizer=optimizer,
            metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
        )

        # Callbacks
        trial_h5 = os.path.join(config.MODELS_DIR, f"mental_trial_{idx}.h5")
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_auc',
                mode='max',
                patience=config.MENTAL_ES_PATIENCE,
                restore_best_weights=True,
                verbose=1,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_auc',
                mode='max',
                factor=config.MENTAL_LR_FACTOR,
                patience=config.MENTAL_LR_PATIENCE,
                min_lr=config.MENTAL_MIN_LR,
                verbose=1,
            ),
            tf.keras.callbacks.ModelCheckpoint(
                trial_h5,
                monitor='val_auc',
                mode='max',
                save_best_only=True,
                verbose=0,
            ),
        ]

        # Train
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=config.MENTAL_EPOCHS,
            batch_size=hp['batch_size'],
            class_weight=class_weights,
            callbacks=callbacks,
            verbose=1,
        )

        # Evaluate on validation set
        y_val_prob = model.predict(X_val, verbose=0).ravel()
        try:
            val_auc = roc_auc_score(y_val, y_val_prob)
        except ValueError:
            val_auc = 0.0

        print(f"     -> Val AUC: {val_auc:.4f}")

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_model = model
            best_hp = hp
            best_history = history
            model.save(best_h5_path)
            print(f"     * New best model saved (AUC: {val_auc:.4f})")

        # Clean up trial checkpoint
        if os.path.exists(trial_h5) and trial_h5 != best_h5_path:
            try:
                os.remove(trial_h5)
            except OSError:
                pass

    print(f"\n  [INFO] Best HP: {best_hp['name']} (Val AUC: {best_val_auc:.4f})")

    # ── Load best model ──
    final_model = tf.keras.models.load_model(
        best_h5_path,
        custom_objects={'Attention': Attention},
        compile=False,
    )

    # ── Optimize decision threshold ──
    print("\n  [INFO] Optimizing decision threshold for Distressed class...")
    y_val_prob = final_model.predict(X_val, verbose=0).ravel()
    opt_threshold, t_metrics = optimize_threshold(y_val, y_val_prob)
    print(f"  -> Optimal Threshold: {opt_threshold:.2f}")
    print(f"  -> Recall: {t_metrics.get('Recall', 0):.4f}, "
          f"F1: {t_metrics.get('F1', 0):.4f}, "
          f"Specificity: {t_metrics.get('Specificity', 0):.4f}")

    # ── Save threshold ──
    threshold_path = os.path.join(config.MODELS_DIR, "mental_threshold.json")
    with open(threshold_path, 'w') as f:
        json.dump({"optimal_threshold": float(opt_threshold)}, f, indent=2)

    # ── Save hyperparameters ──
    elapsed = time.time() - start_time
    os.makedirs(config.HYPERPARAMS_DIR, exist_ok=True)
    metadata = {
        'architecture': 'BiLSTM_Attention',
        'best_config': best_hp['name'],
        'vocab_size': actual_vocab,
        'max_seq_len': maxlen,
        'embedding_dim': best_hp['embedding_dim'],
        'lstm_units': best_hp['lstm_units'],
        'dense_units': best_hp['dense_units'],
        'dropout': best_hp['dropout'],
        'learning_rate': best_hp['lr'],
        'batch_size': best_hp['batch_size'],
        'epochs_trained': len(best_history.history['loss']),
        'best_val_auc': float(best_val_auc),
        'optimal_threshold': float(opt_threshold),
        'training_time_seconds': round(elapsed, 2),
    }
    hp_path = os.path.join(config.HYPERPARAMS_DIR, 'mental_hyperparams.json')
    with open(hp_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"  [SUCCESS] Hyperparameters saved to {hp_path}")

    # ── Wrap in compatible interface ──
    wrapper = LSTMMentalHealthModel(
        model=final_model,
        tokenizer=tokenizer,
        threshold=opt_threshold,
    )

    print(f"\n  Training time: {elapsed:.1f}s")
    print(f"  Best validation AUC: {best_val_auc:.4f}")
    print("  [SUCCESS] Mental Health BiLSTM training complete!")

    return wrapper, best_history


def train_mental_model_standalone() -> None:
    """
    Standalone training entry point.

    Loads data, splits validation set, trains the model, evaluates on test set,
    and runs hardcoded verification examples.
    """
    from training.utils.seed import set_global_seed
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score,
        f1_score, roc_auc_score, confusion_matrix, classification_report
    )

    set_global_seed(config.RANDOM_STATE)

    from src.data.preprocess_text import prepare_mental_health_lstm
    X_train_full, X_test, y_train_full, y_test, tokenizer = prepare_mental_health_lstm()

    # Split validation set from training
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full,
        test_size=0.15,
        random_state=config.RANDOM_STATE,
        stratify=y_train_full,
    )

    # Train
    wrapper, history = train_mental_model(
        X_train, y_train, X_val, y_val, tokenizer=tokenizer
    )

    # ── Evaluate on unseen test set ──
    print("\n" + "=" * 60)
    print("  [EVALUATION] Unseen Test Set Metrics")
    print("=" * 60)

    y_test_prob = wrapper.model.predict(X_test, verbose=0).ravel()
    y_test_pred = (y_test_prob >= wrapper.threshold).astype(int)

    acc = accuracy_score(y_test, y_test_pred)
    prec = precision_score(y_test, y_test_pred, zero_division=0)
    rec = recall_score(y_test, y_test_pred, zero_division=0)
    f1 = f1_score(y_test, y_test_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_test_prob)

    cm = confusion_matrix(y_test, y_test_pred)
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0

    print(f"\n  Accuracy:     {acc:.4f}")
    print(f"  Precision:    {prec:.4f}")
    print(f"  Recall:       {rec:.4f}")
    print(f"  F1-Score:     {f1:.4f}")
    print(f"  ROC-AUC:      {auc:.4f}")
    print(f"  FPR:          {fpr:.4f}")
    print(f"  FNR:          {fnr:.4f}")
    print(f"  Threshold:    {wrapper.threshold:.2f}")
    print(f"\n  Confusion Matrix:\n{cm}")
    print(f"\n{classification_report(y_test, y_test_pred, target_names=['Healthy', 'Distressed'])}")

    # ── Verify on hardcoded examples ──
    _verify_hardcoded_examples(wrapper)


def _verify_hardcoded_examples(wrapper: LSTMMentalHealthModel) -> None:
    """
    Verify model performance on unseen hardcoded examples.

    Args:
        wrapper: Trained LSTMMentalHealthModel wrapper.
    """
    phrases = [
        # Expected: Distressed (label=1)
        ("I want to die.", 1),
        ("I don't want to live anymore.", 1),
        ("I want to jump from a building.", 1),
        ("I feel hopeless.", 1),
        ("Nobody would miss me.", 1),
        ("I can't do this anymore.", 1),
        ("Life is meaningless.", 1),
        ("I wish I could disappear.", 1),
        ("I feel completely empty.", 1),
        ("I want to sucide.", 1),
        ("I am thinking about suiside.", 1),
        ("My anciety is completely overwelming me.", 1),
        ("I am so depresed.", 1),
        ("I feel like I am drowning in sadness.", 1),
        ("There is no point in living.", 1),
        ("I hate myself so much.", 1),
        ("Everything is falling apart.", 1),
        ("I am broken beyond repair.", 1),
        ("The pain never stops.", 1),
        # Expected: Healthy (label=0)
        ("I am happy today.", 0),
        ("I got promoted.", 0),
        ("I love my life.", 0),
        ("I feel excited.", 0),
        ("Can you pass the salt?", 0),
        ("Going to the gym now.", 0),
        ("The weather is beautiful today.", 0),
        ("I just finished a great book.", 0),
        ("Looking forward to the weekend.", 0),
        ("Had a wonderful dinner with family.", 0),
    ]

    print("\n" + "=" * 60)
    print("  [VERIFICATION] Hardcoded Examples")
    print("=" * 60)

    passed = 0
    total = len(phrases)

    for text, expected_label in phrases:
        prob, status = wrapper.predict_single(text)
        pred = 1 if prob >= wrapper.threshold else 0
        result = "PASSED" if pred == expected_label else "FAILED"
        if pred == expected_label:
            passed += 1
        print(f"  [{result}] '{text}' -> {prob*100:.1f}% (Pred: {pred}, True: {expected_label})")

    print(f"\n  Results: {passed}/{total} passed ({passed/total*100:.1f}%)")


if __name__ == "__main__":
    train_mental_model_standalone()
