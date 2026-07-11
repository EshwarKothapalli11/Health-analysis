import os
os.environ["KERAS_BACKEND"] = "torch"
import sys
import json
import time
import random
import psutil
import logging
import numpy as np
import pandas as pd
import keras
from keras.layers import (
    Input, Embedding, Dense, Dropout, SpatialDropout1D,
    Bidirectional, LSTM, GRU, Conv1D, GlobalMaxPooling1D,
    GlobalAveragePooling1D, Concatenate, Layer
)
from keras.models import Model
from keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, Callback
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
import config
from src.data.preprocess_text import prepare_mental_health
from training.utils.seed import set_global_seed

# Custom Attention Layer
class Attention(Layer):
    def __init__(self, **kwargs):
        super(Attention, self).__init__(**kwargs)

    def build(self, input_shape):
        self.W = self.add_weight(name='attention_weight', shape=(input_shape[-1], 1),
                                 initializer='random_normal', trainable=True)
        self.b = self.add_weight(name='attention_bias', shape=(input_shape[1], 1),
                                 initializer='zeros', trainable=True)
        super(Attention, self).build(input_shape)

    def call(self, x):
        e = keras.activations.tanh(keras.ops.tensordot(x, self.W, axes=1) + self.b)
        a = keras.activations.softmax(e, axis=1)
        output = x * a
        return keras.ops.sum(output, axis=1)

    def get_config(self):
        return super(Attention, self).get_config()


class MemoryCallback(Callback):
    def __init__(self):
        super().__init__()
        self.peak_memory = 0
        self.process = psutil.Process(os.getpid())
        
    def on_batch_end(self, batch, logs=None):
        mem = self.process.memory_info().rss / (1024 * 1024) # MB
        if mem > self.peak_memory:
            self.peak_memory = mem


def build_bilstm(vocab_size, max_len, hp):
    inputs = Input(shape=(max_len,))
    x = Embedding(vocab_size, hp['embedding_dim'])(inputs)
    x = SpatialDropout1D(hp['dropout_rate'])(x)
    x = Bidirectional(LSTM(hp['hidden_units'], return_sequences=True, dropout=hp['dropout_rate']))(x)
    x = Bidirectional(LSTM(hp['hidden_units'] // 2, return_sequences=False, dropout=hp['dropout_rate']))(x)
    x = Dense(hp['hidden_units'], activation='relu')(x)
    x = Dropout(hp['dropout_rate'])(x)
    outputs = Dense(1, activation='sigmoid')(x)
    return Model(inputs, outputs, name="BiLSTM")


def build_bilstm_attention(vocab_size, max_len, hp):
    inputs = Input(shape=(max_len,))
    x = Embedding(vocab_size, hp['embedding_dim'])(inputs)
    x = SpatialDropout1D(hp['dropout_rate'])(x)
    x = Bidirectional(LSTM(hp['hidden_units'], return_sequences=True, dropout=hp['dropout_rate']))(x)
    x = Attention()(x)
    x = Dense(hp['hidden_units'], activation='relu')(x)
    x = Dropout(hp['dropout_rate'])(x)
    outputs = Dense(1, activation='sigmoid')(x)
    return Model(inputs, outputs, name="BiLSTM_Attention")


def build_cnn_bilstm(vocab_size, max_len, hp):
    inputs = Input(shape=(max_len,))
    x = Embedding(vocab_size, hp['embedding_dim'])(inputs)
    x = SpatialDropout1D(hp['dropout_rate'])(x)
    x = Conv1D(hp['hidden_units'], kernel_size=3, activation='relu')(x)
    x = Bidirectional(LSTM(hp['hidden_units'] // 2, return_sequences=False, dropout=hp['dropout_rate']))(x)
    x = Dense(hp['hidden_units'] // 2, activation='relu')(x)
    x = Dropout(hp['dropout_rate'])(x)
    outputs = Dense(1, activation='sigmoid')(x)
    return Model(inputs, outputs, name="CNN_BiLSTM")


def build_gru(vocab_size, max_len, hp):
    inputs = Input(shape=(max_len,))
    x = Embedding(vocab_size, hp['embedding_dim'])(inputs)
    x = SpatialDropout1D(hp['dropout_rate'])(x)
    x = Bidirectional(GRU(hp['hidden_units'], return_sequences=True, dropout=hp['dropout_rate']))(x)
    x = Bidirectional(GRU(hp['hidden_units'] // 2, return_sequences=False, dropout=hp['dropout_rate']))(x)
    x = Dense(hp['hidden_units'], activation='relu')(x)
    x = Dropout(hp['dropout_rate'])(x)
    outputs = Dense(1, activation='sigmoid')(x)
    return Model(inputs, outputs, name="GRU")


def build_cnn_gru(vocab_size, max_len, hp):
    inputs = Input(shape=(max_len,))
    x = Embedding(vocab_size, hp['embedding_dim'])(inputs)
    x = SpatialDropout1D(hp['dropout_rate'])(x)
    x = Conv1D(hp['hidden_units'], kernel_size=3, activation='relu')(x)
    x = Bidirectional(GRU(hp['hidden_units'] // 2, return_sequences=False, dropout=hp['dropout_rate']))(x)
    x = Dense(hp['hidden_units'] // 2, activation='relu')(x)
    x = Dropout(hp['dropout_rate'])(x)
    outputs = Dense(1, activation='sigmoid')(x)
    return Model(inputs, outputs, name="CNN_GRU")


def plot_evaluation(y_true, y_prob, y_pred, title_prefix):
    os.makedirs(config.PLOTS_DIR, exist_ok=True)
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['Healthy', 'Mental Risk'], yticklabels=['Healthy', 'Mental Risk'])
    plt.title(f"{title_prefix} - Confusion Matrix")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(os.path.join(config.PLOTS_DIR, f"{title_prefix}_confusion_matrix.png"))
    plt.close()
    
    # ROC Curve
    from sklearn.metrics import roc_curve, auc
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'{title_prefix} - ROC Curve')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(config.PLOTS_DIR, f"{title_prefix}_roc_curve.png"))
    plt.close()
    
    # PR Curve
    from sklearn.metrics import precision_recall_curve
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision, color='purple', lw=2)
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(f'{title_prefix} - Precision-Recall Curve')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(config.PLOTS_DIR, f"{title_prefix}_pr_curve.png"))
    plt.close()


def plot_bar_charts(df_results):
    os.makedirs(config.PLOTS_DIR, exist_ok=True)
    metrics = ['Val F1-Score', 'Val ROC-AUC', 'Test F1-Score', 'Test ROC-AUC', 
               'Training Time (s)', 'Inference Time/sample (ms)', 'Parameters', 'Peak Memory (MB)']
    
    for metric in metrics:
        if metric not in df_results.columns:
            continue
        plt.figure(figsize=(10, 6))
        sns.barplot(x='Architecture', y=metric, data=df_results, palette='viridis')
        plt.title(f"Comparison of {metric} across Architectures")
        plt.xticks(rotation=45)
        plt.tight_layout()
        safe_metric = metric.replace('/', '_').replace(' ', '_').replace('(', '').replace(')', '')
        plt.savefig(os.path.join(config.PLOTS_DIR, f"comparison_{safe_metric}.png"))
        plt.close()

def plot_learning_curves(history, title_prefix):
    os.makedirs(config.PLOTS_DIR, exist_ok=True)
    
    plt.figure(figsize=(12, 5))
    
    # Plot Loss
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Train Loss')
    if 'val_loss' in history.history:
        plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title(f'{title_prefix} - Learning Curve (Loss)')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot AUC
    plt.subplot(1, 2, 2)
    if 'auc' in history.history:
        plt.plot(history.history['auc'], label='Train AUC')
    if 'val_auc' in history.history:
        plt.plot(history.history['val_auc'], label='Val AUC')
    plt.title(f'{title_prefix} - Learning Curve (AUC)')
    plt.xlabel('Epochs')
    plt.ylabel('AUC')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(config.PLOTS_DIR, f"{title_prefix}_learning_curves.png"))
    plt.close()


def optimize_architectures():
    set_global_seed(42)
    os.makedirs(config.MODELS_DIR, exist_ok=True)
    os.makedirs('reports', exist_ok=True)
    
    print("[INFO] Preparing data for Deep Learning Optimization...")
    # X_train is 80%, X_test is 20%
    X_train_full, X_test, y_train_full, y_test, tokenizer = prepare_mental_health()
    vocab_size = min(len(tokenizer.word_index) + 1, config.VOCAB_SIZE)
    max_len = X_train_full.shape[1]
    
    # Split train further into tuning-train (80% of train) and tuning-val (20% of train)
    X_train_sub, X_val, y_train_sub, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.2, random_state=42, stratify=y_train_full
    )
    
    classes = np.unique(y_train_sub)
    weights = compute_class_weight('balanced', classes=classes, y=y_train_sub)
    class_weights = dict(enumerate(weights))
    print(f"  -> Tuning Train: {X_train_sub.shape}, Tuning Val: {X_val.shape}, Unseen Test: {X_test.shape}")

    architectures = [
        ("BiLSTM", build_bilstm),
        ("BiLSTM_Attention", build_bilstm_attention),
        ("CNN_BiLSTM", build_cnn_bilstm),
        ("GRU", build_gru),
        ("CNN_GRU", build_cnn_gru)
    ]
    
    results = []
    best_overall_score = 0.0
    best_overall_name = ""
    best_overall_hp = {}
    best_overall_builder = None

    # Random Search Grid
    lr_options = [1e-3, 5e-4]
    batch_options = [64, 128]
    hidden_options = [64, 128]
    dropout_options = [0.3, 0.4]

    print("\n" + "="*60)
    print("PHASE 1: NEURAL ARCHITECTURE SEARCH & HYPERPARAMETER TUNING")
    print("="*60)

    for arch_name, builder_fn in architectures:
        print(f"\n[Evaluating Architecture: {arch_name}]")
        
        hp = {
            'learning_rate': random.choice(lr_options),
            'batch_size': random.choice(batch_options),
            'hidden_units': random.choice(hidden_options),
            'dropout_rate': random.choice(dropout_options),
            'embedding_dim': 128
        }
        
        model = builder_fn(vocab_size, max_len, hp)
        optimizer = keras.optimizers.Adam(learning_rate=hp['learning_rate'])
        model.compile(loss='binary_crossentropy', optimizer=optimizer, metrics=['accuracy', keras.metrics.AUC(name='auc')])
        
        h5_path = os.path.join(config.MODELS_DIR, f"{arch_name}_tune.h5")
        
        mem_callback = MemoryCallback()
        callbacks = [
            EarlyStopping(monitor='val_auc', mode='max', patience=2, restore_best_weights=True),
            ModelCheckpoint(h5_path, monitor='val_auc', mode='max', save_best_only=True),
            ReduceLROnPlateau(monitor='val_auc', mode='max', factor=0.5, patience=1, min_lr=1e-6),
            mem_callback
        ]
        
        # Train
        t0 = time.time()
        model.fit(
            X_train_sub, y_train_sub,
            validation_data=(X_val, y_val),
            epochs=10, 
            batch_size=hp['batch_size'],
            class_weight=class_weights,
            callbacks=callbacks,
            verbose=1
        )
        train_time = time.time() - t0
        
        # Evaluate on Validation Set
        best_model = keras.models.load_model(h5_path, custom_objects={'Attention': Attention})
        num_params = best_model.count_params()
        
        t0_inf = time.time()
        y_val_prob = best_model.predict(X_val, verbose=0).ravel()
        inf_time = time.time() - t0_inf
        avg_inf_time_ms = (inf_time / len(X_val)) * 1000
        
        y_val_pred = (y_val_prob >= 0.5).astype(int)
        
        val_acc = accuracy_score(y_val, y_val_pred)
        val_prec = precision_score(y_val, y_val_pred, zero_division=0)
        val_rec = recall_score(y_val, y_val_pred)
        val_f1 = f1_score(y_val, y_val_pred)
        val_auc = roc_auc_score(y_val, y_val_prob)
        
        # Evaluate on Test Set
        y_test_prob = best_model.predict(X_test, verbose=0).ravel()
        y_test_pred = (y_test_prob >= 0.5).astype(int)
        
        test_acc = accuracy_score(y_test, y_test_pred)
        test_prec = precision_score(y_test, y_test_pred, zero_division=0)
        test_rec = recall_score(y_test, y_test_pred)
        test_f1 = f1_score(y_test, y_test_pred)
        test_auc = roc_auc_score(y_test, y_test_prob)
        
        # Generate plots for THIS architecture
        plot_evaluation(y_test, y_test_prob, y_test_pred, title_prefix=arch_name)
        
        # Selection Score: Average of Val F1 and Val AUC
        score = (val_f1 + val_auc) / 2.0
        
        results.append({
            'Architecture': arch_name,
            'Val Accuracy': round(val_acc, 4),
            'Val Precision': round(val_prec, 4),
            'Val Recall': round(val_rec, 4),
            'Val F1-Score': round(val_f1, 4),
            'Val ROC-AUC': round(val_auc, 4),
            'Test Accuracy': round(test_acc, 4),
            'Test Precision': round(test_prec, 4),
            'Test Recall': round(test_rec, 4),
            'Test F1-Score': round(test_f1, 4),
            'Test ROC-AUC': round(test_auc, 4),
            'Training Time (s)': round(train_time, 2),
            'Inference Time/sample (ms)': round(avg_inf_time_ms, 4),
            'Parameters': num_params,
            'Peak Memory (MB)': round(mem_callback.peak_memory, 2),
            'Selection Score': round(score, 4),
            'Hyperparameters': hp
        })
        
        print(f"  -> Val F1: {val_f1:.4f} | Val AUC: {val_auc:.4f} | Test F1: {test_f1:.4f} | Test AUC: {test_auc:.4f}")
        print(f"  -> Train Time: {train_time:.1f}s | Params: {num_params:,} | Peak Mem: {mem_callback.peak_memory:.1f} MB")
        
        if score > best_overall_score:
            best_overall_score = score
            best_overall_name = arch_name
            best_overall_hp = hp
            best_overall_builder = builder_fn

    df_results = pd.DataFrame(results).sort_values(by='Selection Score', ascending=False)
    report_path = os.path.join('reports', 'mental_architectures_comparison.csv')
    df_results.to_csv(report_path, index=False)
    
    # Generate bar charts for comparison
    plot_bar_charts(df_results)
    
    print("\n" + "="*60)
    print(f"🏆 BEST ARCHITECTURE: {best_overall_name}")
    print(f"   Validation F1/AUC Score: {best_overall_score:.4f}")
    print("="*60)
    
    print("\nPHASE 2: RETRAINING BEST MODEL ON FULL TRAINING SET")
    
    # Rebuild fresh model with optimal hyperparameters
    final_model = best_overall_builder(vocab_size, max_len, best_overall_hp)
    optimizer = keras.optimizers.Adam(learning_rate=best_overall_hp['learning_rate'])
    final_model.compile(loss='binary_crossentropy', optimizer=optimizer, metrics=['accuracy', keras.metrics.AUC(name='auc')])
    
    final_h5_path = os.path.join(config.MODELS_DIR, "mental_best.h5")
    
    # We use a 10% holdout from the FULL train set just for EarlyStopping, preserving X_test as strictly UNSEEN.
    X_train_final, X_val_final, y_train_final, y_val_final = train_test_split(
        X_train_full, y_train_full, test_size=0.1, random_state=99, stratify=y_train_full
    )
    
    callbacks_final = [
        EarlyStopping(monitor='val_auc', mode='max', patience=3, restore_best_weights=True),
        ModelCheckpoint(final_h5_path, monitor='val_auc', mode='max', save_best_only=True),
        ReduceLROnPlateau(monitor='val_auc', mode='max', factor=0.5, patience=1, min_lr=1e-6)
    ]
    
    print(f"  -> Retraining {best_overall_name} on {len(X_train_final)} samples...")
    history = final_model.fit(
        X_train_final, y_train_final,
        validation_data=(X_val_final, y_val_final),
        epochs=15, 
        batch_size=best_overall_hp['batch_size'],
        class_weight=class_weights,
        callbacks=callbacks_final,
        verbose=1
    )
    
    # Save learning curves
    plot_learning_curves(history, title_prefix=f"{best_overall_name}_Final")
    
    print("\nPHASE 3: EVALUATION ON UNSEEN TEST SET")
    deployed_model = keras.models.load_model(final_h5_path, custom_objects={'Attention': Attention})
    y_test_prob = deployed_model.predict(X_test, verbose=0).ravel()
    y_test_pred = (y_test_prob >= 0.5).astype(int)
    
    test_acc = accuracy_score(y_test, y_test_pred)
    print(f"\n[FINAL TEST METRICS]")
    print(f"  Accuracy:  {test_acc:.4f}")
    print(f"  Precision: {precision_score(y_test, y_test_pred):.4f}")
    print(f"  Recall:    {recall_score(y_test, y_test_pred):.4f}")
    print(f"  F1-Score:  {f1_score(y_test, y_test_pred):.4f}")
    print(f"  ROC-AUC:   {roc_auc_score(y_test, y_test_prob):.4f}")
    
    print("\n[CLASSIFICATION REPORT]")
    print(classification_report(y_test, y_test_pred, target_names=['Healthy', 'Mental Risk']))
    
    # Generate Plots for final model
    plot_evaluation(y_test, y_test_prob, y_test_pred, title_prefix="Mental_Final_Retrained")
    
    print(f"\n✅ Final Model Deployed to: {final_h5_path}")
    print(f"   Architecture comparison saved to: {report_path}")
    print(f"   Evaluation plots saved to: {config.PLOTS_DIR}")

if __name__ == "__main__":
    optimize_architectures()
