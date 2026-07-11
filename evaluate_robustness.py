import json
import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    brier_score_loss, log_loss, confusion_matrix, roc_curve, precision_recall_curve
)
import seaborn as sns
from sklearn.calibration import calibration_curve

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config
from training.models.mental_model import DistilBertMentalHealthModel


def compute_ece(y_true, y_prob, n_bins=10):
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins)
    bins = np.linspace(0., 1., n_bins + 1)
    binids = np.digitize(y_prob, bins) - 1
    bin_total = np.bincount(binids, minlength=len(bins))
    nonzero = bin_total != 0
    ece = np.sum(np.abs(prob_true - prob_pred) * (bin_total[nonzero] / len(y_prob)))
    return ece


def plot_metrics(y_true, y_prob, y_pred, save_prefix):
    # 1. Confusion Matrix
    plt.figure(figsize=(6, 5))
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Healthy', 'Depressed'], yticklabels=['Healthy', 'Depressed'])
    plt.title('Robustness Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(f"{save_prefix}_confusion_matrix.png", dpi=300)
    plt.close()
    
    # 2. ROC Curve
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Robustness ROC Curve')
    plt.legend(loc="lower right")
    plt.savefig(f"{save_prefix}_roc_curve.png", dpi=300)
    plt.close()
    
    # 3. Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    plt.figure(figsize=(7, 6))
    plt.plot(recall, precision, color='blue', lw=2)
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Robustness Precision-Recall Curve')
    plt.savefig(f"{save_prefix}_pr_curve.png", dpi=300)
    plt.close()
    
    # 4. Reliability Diagram
    plt.figure(figsize=(7, 6))
    plt.plot([0, 1], [0, 1], "k:", label="Perfectly Calibrated")
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10)
    plt.plot(prob_pred, prob_true, "s-", label="Calibrated DistilBERT")
    plt.ylabel("Fraction of positives")
    plt.xlabel("Mean predicted probability")
    plt.legend(loc="lower right")
    plt.title("Robustness Reliability Diagram")
    plt.grid(True, alpha=0.3)
    plt.savefig(f"{save_prefix}_reliability_diagram.png", dpi=300)
    plt.close()
    
    # 5. Confidence Histogram
    plt.figure(figsize=(7, 5))
    plt.hist(y_prob, bins=20, color='purple', edgecolor='black', alpha=0.7)
    plt.title("Robustness Confidence Histogram")
    plt.xlabel("Predicted Probability (Class 1)")
    plt.ylabel("Frequency")
    plt.savefig(f"{save_prefix}_confidence_histogram.png", dpi=300)
    plt.close()


def run_robustness_evaluation():
    print("[INFO] Starting Comprehensive Robustness Evaluation...")
    os.makedirs('reports', exist_ok=True)
    
    # 1. Load Data
    data_path = 'data/robustness_sentences.json'
    if not os.path.exists(data_path):
        print(f"  [ERROR] {data_path} not found. Run generate_robustness_dataset.py first.")
        return
        
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    texts = [item['text'] for item in data]
    y_true = np.array([item['label'] for item in data])
    categories = [item['category'] for item in data]
    
    print(f"  -> Loaded {len(texts)} robustness samples across 12 categories.")
    
    # 2. Load Calibrated Model
    try:
        model = DistilBertMentalHealthModel.load(
            config.MENTAL_DISTILBERT_DIR,
            config.MENTAL_TOKENIZER_DIR
        )
        print(f"  -> Model loaded with Temperature = {model.temperature:.4f}")
    except Exception as e:
        print(f"  [ERROR] Could not load model: {e}")
        return

    # 3. Predict
    print("  -> Generating predictions (this includes Temperature Scaling)...")
    probs = model.predict_proba(texts)
    y_prob = probs[:, 1]
    y_pred = np.argmax(probs, axis=1)
    
    # 4. Compute Metrics
    metrics = {
        'Accuracy': float(accuracy_score(y_true, y_pred)),
        'Precision': float(precision_score(y_true, y_pred)),
        'Recall': float(recall_score(y_true, y_pred)),
        'F1-Score': float(f1_score(y_true, y_pred)),
        'ROC-AUC': float(roc_auc_score(y_true, y_prob)),
        'Brier_Score': float(brier_score_loss(y_true, y_prob)),
        'ECE': float(compute_ece(y_true, y_prob)),
        'NLL': float(log_loss(y_true, y_prob))
    }
    
    print("\n  [Robustness Evaluation Metrics]")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
        
    metrics_path = os.path.join('reports', 'robustness_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=4)
        
    # 5. Generate Plots
    save_prefix = os.path.join('reports', 'robustness')
    plot_metrics(y_true, y_prob, y_pred, save_prefix)
    print(f"  -> Generated 5 robustness plots in reports/robustness_*.png")
    
    # 6. Error Analysis
    errors = []
    for i in range(len(texts)):
        if y_pred[i] != y_true[i]:
            errors.append({
                'Text': texts[i],
                'Category': categories[i],
                'True_Label': y_true[i],
                'Predicted_Label': y_pred[i],
                'Probability_Class_1': float(y_prob[i])
            })
            
    if errors:
        df_errors = pd.DataFrame(errors)
        df_errors = df_errors.sort_values(by='Probability_Class_1', ascending=False)
        error_path = os.path.join('reports', 'robustness_error_analysis.csv')
        df_errors.to_csv(error_path, index=False)
        print(f"\n  -> Found {len(errors)} errors out of {len(texts)} samples.")
        print(f"  -> Detailed error analysis saved to: {error_path}")
        
        print("\n  [Error Breakdown by Category]")
        print(df_errors['Category'].value_counts().to_string())
    else:
        print("\n  -> Found 0 errors! Model is 100% robust on this test set.")
        
    print("\n[SUCCESS] Robustness evaluation completed.")

if __name__ == "__main__":
    run_robustness_evaluation()
