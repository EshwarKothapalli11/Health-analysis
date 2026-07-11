"""
test_models.py — Unit tests for model architectures and output shapes.
"""

import numpy as np
import pytest


def test_diabetes_model_output_shape():
    """Test that diabetes Stacking Ensemble produces correct output shape."""
    from src.models.diabetes_model import build_stacking_ensemble
    model = build_stacking_ensemble({}, {}, {})
    # Fit on minimal data so predict works
    X_dummy = np.random.rand(20, 8).astype(np.float32)
    y_dummy = np.array([0, 1] * 10)
    model.fit(X_dummy, y_dummy)
    X_test = np.random.rand(4, 8).astype(np.float32)
    proba = model.predict_proba(X_test)
    assert proba.shape == (4, 2), f"Expected (4, 2), got {proba.shape}"
    pred = model.predict(X_test)
    assert pred.shape == (4,), f"Expected (4,), got {pred.shape}"


def test_heart_model_output_shape():
    """Test that heart Calibrated Stacking Ensemble produces correct output shape."""
    from src.models.heart_model import build_calibrated_stacking_ensemble
    model = build_calibrated_stacking_ensemble({}, {}, {})
    # Fit on minimal data so predict works
    X_dummy = np.random.rand(20, 13).astype(np.float32)
    y_dummy = np.array([0, 1] * 10)
    model.fit(X_dummy, y_dummy)
    X_test = np.random.rand(4, 13).astype(np.float32)
    proba = model.predict_proba(X_test)
    assert proba.shape == (4, 2), f"Expected (4, 2), got {proba.shape}"
    pred = model.predict(X_test)
    assert pred.shape == (4,), f"Expected (4,), got {pred.shape}"


def test_mental_bilstm_output_shape():
    """Test that mental health BiLSTM produces correct output shape."""
    from training.models.mental_model import build_mental_model
    model = build_mental_model(
        vocab_size=1000,
        embedding_dim=32,
        maxlen=50,
        lstm_units=32,
        dense_units=16,
        dropout_rate=0.2,
    )
    # Create dummy padded sequences
    X_test = np.random.randint(0, 999, size=(4, 50))
    output = model.predict(X_test, verbose=0)
    assert output.shape == (4, 1), f"Expected (4, 1), got {output.shape}"


def test_mental_bilstm_output_range():
    """Test that BiLSTM output probabilities are between 0 and 1."""
    from training.models.mental_model import build_mental_model
    model = build_mental_model(
        vocab_size=1000,
        embedding_dim=32,
        maxlen=50,
        lstm_units=32,
        dense_units=16,
        dropout_rate=0.2,
    )
    X_test = np.random.randint(0, 999, size=(10, 50))
    output = model.predict(X_test, verbose=0).flatten()
    assert (output >= 0).all() and (output <= 1).all(), "Output should be in [0, 1]"


def test_mental_wrapper_predict_proba():
    """Test that LSTMMentalHealthModel wrapper produces correct predict_proba shape."""
    from training.models.mental_model import build_mental_model, LSTMMentalHealthModel
    from tensorflow.keras.preprocessing.text import Tokenizer

    # Build a small model
    model = build_mental_model(
        vocab_size=100,
        embedding_dim=16,
        maxlen=20,
        lstm_units=16,
        dense_units=8,
        dropout_rate=0.1,
    )

    # Fit a tiny tokenizer
    tokenizer = Tokenizer(num_words=100, oov_token='<OOV>')
    tokenizer.fit_on_texts(["hello world", "i am sad", "feeling great"])

    wrapper = LSTMMentalHealthModel(model=model, tokenizer=tokenizer, threshold=0.5)

    # Test predict_proba
    result = wrapper.predict_proba(["hello world", "i am sad"])
    assert result.shape == (2, 2), f"Expected (2, 2), got {result.shape}"
    # Probabilities should sum to 1
    row_sums = result.sum(axis=1)
    np.testing.assert_allclose(row_sums, 1.0, atol=1e-5)


def test_mental_wrapper_predict_single():
    """Test that predict_single returns a probability and status string."""
    from training.models.mental_model import build_mental_model, LSTMMentalHealthModel
    from tensorflow.keras.preprocessing.text import Tokenizer

    model = build_mental_model(
        vocab_size=100,
        embedding_dim=16,
        maxlen=20,
        lstm_units=16,
        dense_units=8,
        dropout_rate=0.1,
    )

    tokenizer = Tokenizer(num_words=100, oov_token='<OOV>')
    tokenizer.fit_on_texts(["hello world", "test text"])

    wrapper = LSTMMentalHealthModel(model=model, tokenizer=tokenizer, threshold=0.5)

    prob, status = wrapper.predict_single("hello world")
    assert isinstance(prob, float), f"Expected float, got {type(prob)}"
    assert 0.0 <= prob <= 1.0, f"Probability should be in [0, 1], got {prob}"
    assert status in ["Healthy", "Depressed/Stressed"], f"Unexpected status: {status}"


def test_diabetes_model_output_range():
    """Test that diabetes Stacking Ensemble predict_proba is between 0 and 1."""
    from src.models.diabetes_model import build_stacking_ensemble
    model = build_stacking_ensemble({}, {}, {})
    X_dummy = np.random.rand(20, 8).astype(np.float32)
    y_dummy = np.array([0, 1] * 10)
    model.fit(X_dummy, y_dummy)
    X_test = np.random.rand(10, 8).astype(np.float32)
    proba = model.predict_proba(X_test)[:, 1]
    assert (proba >= 0).all() and (proba <= 1).all(), "Output should be in [0, 1]"


def test_heart_model_output_range():
    """Test that heart Calibrated Stacking predict_proba is between 0 and 1."""
    from src.models.heart_model import build_calibrated_stacking_ensemble
    model = build_calibrated_stacking_ensemble({}, {}, {})
    X_dummy = np.random.rand(20, 13).astype(np.float32)
    y_dummy = np.array([0, 1] * 10)
    model.fit(X_dummy, y_dummy)
    X_test = np.random.rand(10, 13).astype(np.float32)
    proba = model.predict_proba(X_test)[:, 1]
    assert (proba >= 0).all() and (proba <= 1).all(), "Output should be in [0, 1]"


def test_preprocessing_consistency():
    """Test that clean_text_lstm produces consistent output."""
    from src.data.preprocess_text import clean_text_lstm

    text = "I don't want to LIVE anymore!!! https://example.com"
    cleaned1 = clean_text_lstm(text)
    cleaned2 = clean_text_lstm(text)
    assert cleaned1 == cleaned2, "Preprocessing should be deterministic"
    assert "not" in cleaned1, "Negation should be preserved"
    assert "https" not in cleaned1, "URLs should be removed"
    assert cleaned1 == cleaned1.lower(), "Output should be lowercase"


def test_preprocessing_contractions():
    """Test that contractions are properly expanded."""
    from src.data.preprocess_text import clean_text_lstm

    assert "do not" in clean_text_lstm("I don't feel good")
    assert "cannot" in clean_text_lstm("I can't cope")
    assert "will not" in clean_text_lstm("I won't survive")
    assert "i am" in clean_text_lstm("I'm so depressed")


def test_preprocessing_spelling():
    """Test that common spelling mistakes are corrected."""
    from src.data.preprocess_text import clean_text_lstm

    assert "suicide" in clean_text_lstm("I want to sucide")
    assert "depressed" in clean_text_lstm("I am depresed")
    assert "anxiety" in clean_text_lstm("My anciety is bad")
    assert "overwhelmed" in clean_text_lstm("I feel overwelmed")
