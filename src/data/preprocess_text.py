"""
preprocess_text.py — Preprocessing functions for mental health text data.

Provides two pipelines:
  1. LSTM pipeline (primary) — clean_text_lstm() + Keras Tokenizer
  2. Transformer pipeline (deprecated) — clean_text_transformer() + HuggingFace Tokenizer

The LSTM pipeline preserves negation words, expands contractions, and
corrects common spelling mistakes to maximize semantic fidelity for
the Bidirectional LSTM model.
"""

import os
import pickle
import re
import sys
import random
from typing import Any, Tuple, List

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
import config


# ═══════════════════════════════════════════════════════════
# Contraction Expansion Dictionary
# ═══════════════════════════════════════════════════════════
CONTRACTIONS = {
    "i'm": "i am", "i've": "i have", "i'll": "i will", "i'd": "i would",
    "you're": "you are", "you've": "you have", "you'll": "you will", "you'd": "you would",
    "he's": "he is", "he'll": "he will", "he'd": "he would",
    "she's": "she is", "she'll": "she will", "she'd": "she would",
    "it's": "it is", "it'll": "it will", "it'd": "it would",
    "we're": "we are", "we've": "we have", "we'll": "we will", "we'd": "we would",
    "they're": "they are", "they've": "they have", "they'll": "they will", "they'd": "they would",
    "that's": "that is", "that'll": "that will", "that'd": "that would",
    "who's": "who is", "who'll": "who will", "who'd": "who would",
    "what's": "what is", "what'll": "what will", "what'd": "what would",
    "where's": "where is", "where'll": "where will", "where'd": "where would",
    "when's": "when is", "when'll": "when will", "when'd": "when would",
    "why's": "why is", "why'll": "why will", "why'd": "why would",
    "how's": "how is", "how'll": "how will", "how'd": "how would",
    "there's": "there is", "there'll": "there will", "there'd": "there would",
    "here's": "here is",
    "let's": "let us",
    "don't": "do not", "doesn't": "does not", "didn't": "did not",
    "won't": "will not", "wouldn't": "would not",
    "can't": "cannot", "couldn't": "could not",
    "shouldn't": "should not",
    "mustn't": "must not",
    "isn't": "is not", "aren't": "are not", "wasn't": "was not", "weren't": "were not",
    "hasn't": "has not", "haven't": "have not", "hadn't": "had not",
    "ain't": "am not",
    "gonna": "going to", "gotta": "got to", "wanna": "want to",
    "kinda": "kind of", "sorta": "sort of",
    "dunno": "do not know", "lemme": "let me",
    "dont": "do not", "cant": "cannot", "wont": "will not",
    "doesnt": "does not", "didnt": "did not",
    "isnt": "is not", "arent": "are not", "wasnt": "was not",
    "werent": "were not", "hasnt": "has not", "havent": "have not",
    "hadnt": "had not", "shouldnt": "should not", "wouldnt": "would not",
    "couldnt": "could not", "mustnt": "must not",
}

# ═══════════════════════════════════════════════════════════
# Common Spelling Corrections (mental health domain)
# ═══════════════════════════════════════════════════════════
SPELLING_CORRECTIONS = {
    "sucide": "suicide", "suiside": "suicide", "suisid": "suicide",
    "suicde": "suicide", "suicidal": "suicidal",
    "depresed": "depressed", "depressd": "depressed", "depres": "depressed",
    "depresion": "depression", "depreson": "depression",
    "anciety": "anxiety", "anxity": "anxiety", "anxeity": "anxiety",
    "anixety": "anxiety", "anxious": "anxious",
    "stresed": "stressed", "strest": "stressed", "stres": "stress",
    "overwelmed": "overwhelmed", "overwelm": "overwhelm",
    "panik": "panic", "panick": "panic",
    "insomina": "insomnia", "insomia": "insomnia",
    "theraphy": "therapy", "therapist": "therapist",
    "psycologist": "psychologist", "psycology": "psychology",
    "counceling": "counseling", "councilor": "counselor",
    "lonliness": "loneliness", "lonley": "lonely", "lonly": "lonely",
    "hopless": "hopeless", "hopelessnes": "hopelessness",
    "worthles": "worthless", "worthlesness": "worthlessness",
    "helples": "helpless", "helplesness": "helplessness",
    "selfharm": "self harm", "self-harm": "self harm",
    "ptsd": "post traumatic stress disorder",
    "ocd": "obsessive compulsive disorder",
    "adhd": "attention deficit disorder",
    "bipolar": "bipolar",
    "schizophrenia": "schizophrenia",
    "anorexia": "anorexia", "bulemia": "bulimia", "bulimea": "bulimia",
    "trama": "trauma", "truama": "trauma",
    "emotionaly": "emotionally", "emotionly": "emotionally",
    "mentaly": "mentally", "mentall": "mentally",
    "suicde": "suicide", "suidice": "suicide",
}


def clean_text_lstm(text: str) -> str:
    """
    Clean text for LSTM model with semantic preservation.

    Applies:
      1. Lowercase
      2. URL and HTML removal
      3. Contraction expansion (preserves negation)
      4. Spelling correction for mental health terms
      5. Non-alphabetic character removal (preserves spaces)
      6. Whitespace normalization

    Preserves negation words (not, no, never, nobody, nothing, etc.)
    and does NOT remove stopwords.

    Args:
        text: Raw input text string.

    Returns:
        Cleaned text string.
    """
    if not isinstance(text, str):
        return ""

    # Lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)

    # Remove HTML tags
    text = re.sub(r'<[^>]+>', '', text)

    # Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)

    # Expand contractions (must happen before punctuation removal)
    words = text.split()
    expanded = []
    for word in words:
        # Strip trailing punctuation for lookup, but keep the word
        clean_w = word.strip(".,!?;:\"'()[]{}…")
        if clean_w in CONTRACTIONS:
            expanded.append(CONTRACTIONS[clean_w])
        else:
            expanded.append(word)
    text = " ".join(expanded)

    # Apply spelling corrections
    words = text.split()
    corrected = []
    for word in words:
        clean_w = re.sub(r'[^a-z]', '', word)
        if clean_w in SPELLING_CORRECTIONS:
            corrected.append(SPELLING_CORRECTIONS[clean_w])
        else:
            corrected.append(word)
    text = " ".join(corrected)

    # Remove non-alphabetic characters (preserve spaces)
    text = re.sub(r'[^a-z\s]', '', text)

    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    return text


def clean_text_transformer(text: str) -> str:
    """
    Clean text for Transformer models (DistilBERT) and subword tokenizers.
    Preserves casing, punctuation, and grammatical structure to maintain semantic context.

    DEPRECATED: Use clean_text_lstm() for the primary LSTM pipeline.
    """
    if not isinstance(text, str):
        return ""
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# Legacy alias for backward compatibility
def clean_text(text: str) -> str:
    """Legacy alias for clean_text_lstm(). Used by older code paths."""
    return clean_text_lstm(text)


def texts_to_padded(
    texts: List[str],
    tokenizer: Any,
    maxlen: int = None
) -> np.ndarray:
    """
    Convert a list of text strings to padded integer sequences.

    Args:
        texts: List of cleaned text strings.
        tokenizer: Fitted Keras Tokenizer.
        maxlen: Maximum sequence length. Defaults to config.MAX_TEXT_LEN.

    Returns:
        np.ndarray of shape (n_samples, maxlen).
    """
    if maxlen is None:
        maxlen = config.MAX_TEXT_LEN

    from tensorflow.keras.preprocessing.sequence import pad_sequences
    sequences = tokenizer.texts_to_sequences(texts)
    padded = pad_sequences(sequences, maxlen=maxlen, padding='post', truncating='post')
    return padded


# ═══════════════════════════════════════════════════════════
# Data Augmentation
# ═══════════════════════════════════════════════════════════

def augment_text(text: str) -> str:
    """
    Apply synthetic spelling mistakes and informal abbreviations to improve model robustness.

    Args:
        text: Clean text string.

    Returns:
        Augmented text with random misspellings applied.
    """
    words = text.split()
    augmented = []

    replacements = {
        'suicide': ['sucide', 'suiside', 'suisid', 'suicidal'],
        'depressed': ['depresed', 'depressd', 'depres', 'sad'],
        'depression': ['depresion', 'depreson'],
        'anxiety': ['anciety', 'anxity', 'anxeity'],
        'stressed': ['stresed', 'strest'],
        'stress': ['stres'],
        'overwhelmed': ['overwelmed', 'overwelm'],
        'want to': ['wanna'],
        'going to': ['gonna'],
        'do not': ['dont'],
        'cannot': ['cant'],
    }

    for word in words:
        clean_w = word.lower().strip(".,!?")
        if clean_w in replacements and random.random() < 0.7:
            sub = random.choice(replacements[clean_w])
            augmented.append(sub)
        else:
            augmented.append(word)

    return " ".join(augmented)


def generate_paraphrases(
    texts: List[str],
    labels: np.ndarray
) -> Tuple[List[str], np.ndarray]:
    """
    Generate semantic paraphrases for distressed examples to augment the training set.

    Args:
        texts: List of training text strings.
        labels: Array of labels.

    Returns:
        Tuple of (augmented_texts, augmented_labels).
    """
    print("  -> Augmenting training data with misspellings and paraphrases...")
    aug_texts = []
    aug_labels = []

    # Common high-risk paraphrases
    paraphrase_bank = [
        "i feel like ending it all",
        "there is no point in continuing",
        "i just want to disappear forever",
        "i cannot take this pain anymore",
        "nobody would care if i was gone",
        "i am thinking about jumping",
        "life is completely meaningless to me now",
        "i want to go to sleep and never wake up",
        "i want to die",
        "i do not want to live anymore",
        "i want to cut myself",
        "i am going to kill myself",
        "i hate my life and want it to end",
        "please let me die",
        "everything feels hopeless and dark",
        "i feel so alone and empty inside",
        "i am overwhelmed and cannot cope anymore",
        "nothing brings me joy anymore",
        "i feel worthless and broken",
        "i am exhausted from pretending to be okay",
    ]

    for text, label in zip(texts, labels):
        # 1. Add the original text
        aug_texts.append(text)
        aug_labels.append(label)

        # 2. If it's a distressed example (label 1), add augmented version
        if label == 1:
            if random.random() < 0.5:
                aug_texts.append(augment_text(text))
                aug_labels.append(1)

    # Add manual paraphrases
    for phrase in paraphrase_bank:
        aug_texts.append(phrase)
        aug_labels.append(1)
        aug_texts.append(augment_text(phrase))
        aug_labels.append(1)

    return aug_texts, np.array(aug_labels)


# ═══════════════════════════════════════════════════════════
# PRIMARY PIPELINE — LSTM (Keras Tokenizer)
# ═══════════════════════════════════════════════════════════

def prepare_mental_health_lstm() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Any]:
    """
    Full preprocessing pipeline for the mental health text dataset using Keras Tokenizer.

    Pipeline:
      1. Load CSV
      2. Clean text with clean_text_lstm() (contraction expansion, spelling correction)
      3. Stratified train/test split
      4. Augment training data (misspellings + paraphrases for distressed class)
      5. Fit Keras Tokenizer on training texts (OOV token, configurable vocab size)
      6. Convert texts to padded sequences
      7. Save tokenizer as .pkl

    Returns:
        Tuple of (X_train, X_test, y_train, y_test, tokenizer).
    """
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.preprocessing.sequence import pad_sequences

    print("\n[INFO] Preparing Mental Health text dataset (LSTM Mode)...")

    # Load and clean
    df = pd.read_csv("data/raw/mental_health.csv")
    df['text_clean'] = df['text'].apply(clean_text_lstm)
    df = df[df['text_clean'].str.len() > 0].reset_index(drop=True)

    texts = df['text_clean'].tolist()
    y = df['label'].values.astype(np.float32)

    print(f"  Total samples: {len(texts)}")
    print(f"  Label distribution: {dict(zip(*np.unique(y, return_counts=True)))}")

    # Split raw texts first
    texts_train, texts_test, y_train, y_test = train_test_split(
        texts, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y
    )

    # Augment ONLY the training split
    texts_train_aug, y_train_aug = generate_paraphrases(texts_train, y_train)

    # Fit Keras Tokenizer on training texts ONLY
    vocab_size = config.MENTAL_VOCAB_SIZE
    maxlen = config.MENTAL_MAX_SEQ_LEN

    tokenizer = Tokenizer(
        num_words=vocab_size,
        oov_token=config.OOV_TOKEN,
        filters='!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~\t\n',
        lower=True,
    )
    tokenizer.fit_on_texts(texts_train_aug)
    actual_vocab = min(len(tokenizer.word_index) + 1, vocab_size)
    print(f"  Vocab Size (configured): {vocab_size}, Actual unique tokens: {len(tokenizer.word_index)}")

    # Convert to padded sequences
    X_train = texts_to_padded(texts_train_aug, tokenizer, maxlen=maxlen)
    X_test = texts_to_padded(texts_test, tokenizer, maxlen=maxlen)

    # Save tokenizer as .pkl
    os.makedirs(config.SCALERS_DIR, exist_ok=True)
    tokenizer_path = os.path.join(config.SCALERS_DIR, "mental_tokenizer.pkl")
    with open(tokenizer_path, 'wb') as f:
        pickle.dump(tokenizer, f)
    print(f"  [SUCCESS] Tokenizer saved to {tokenizer_path}")

    print(f"  [SUCCESS] Mental Health data ready - Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"  Label distribution (Augmented Train): {dict(zip(*np.unique(y_train_aug, return_counts=True)))}")

    return X_train, X_test, y_train_aug, y_test, tokenizer


# ═══════════════════════════════════════════════════════════
# DEPRECATED PIPELINE — Transformer (HuggingFace Tokenizer)
# ═══════════════════════════════════════════════════════════

def prepare_mental_health() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Any]:
    """
    DEPRECATED: Full preprocessing pipeline using HuggingFace subword tokenizer.

    Kept for backward compatibility with the DistilBERT pipeline.
    Use prepare_mental_health_lstm() for the primary LSTM pipeline.
    """
    from transformers import AutoTokenizer
    print("\n[INFO] Preparing Mental Health text dataset (Subword/BPE Mode - DEPRECATED)...")

    df = pd.read_csv("data/raw/mental_health.csv")
    df['text_clean'] = df['text'].apply(clean_text_transformer)
    df = df[df['text_clean'].str.len() > 0].reset_index(drop=True)

    texts = df['text_clean'].tolist()
    y = df['label'].values.astype(np.float32)

    texts_train, texts_test, y_train, y_test = train_test_split(
        texts, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y
    )

    texts_train_aug, y_train_aug = generate_paraphrases(texts_train, y_train)

    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

    print("  -> Tokenizing sequences (this may take a moment)...")
    train_encodings = tokenizer(
        texts_train_aug,
        truncation=True,
        padding='max_length',
        max_length=config.MAX_TEXT_LEN,
        return_tensors='np'
    )
    X_train = train_encodings['input_ids']

    test_encodings = tokenizer(
        texts_test,
        truncation=True,
        padding='max_length',
        max_length=config.MAX_TEXT_LEN,
        return_tensors='np'
    )
    X_test = test_encodings['input_ids']

    tokenizer_path = os.path.join(config.SCALERS_DIR, "mental_tokenizer")
    os.makedirs(tokenizer_path, exist_ok=True)
    tokenizer.save_pretrained(tokenizer_path)

    pkl_path = os.path.join(config.SCALERS_DIR, "mental_tokenizer.pkl")
    with open(pkl_path, 'wb') as f:
        pickle.dump({"type": "huggingface", "path": tokenizer_path}, f)

    print(f"  [SUCCESS] Mental Health data ready - Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"  Label distribution (Augmented Train): {dict(zip(*np.unique(y_train_aug, return_counts=True)))}")

    return X_train, X_test, y_train_aug, y_test, tokenizer


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, tokenizer = prepare_mental_health_lstm()
