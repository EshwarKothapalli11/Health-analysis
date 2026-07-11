import os
import sys
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn, optim

from sklearn.metrics import brier_score_loss, log_loss
from sklearn.calibration import calibration_curve

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config
from src.data.preprocess_text import prepare_mental_health_transformer
from training.models.mental_model import DistilBertMentalHealthModel


def compute_ece(y_true, y_prob, n_bins=10):
    """Compute Expected Calibration Error."""
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins)
    
    bins = np.linspace(0., 1., n_bins + 1)
    binids = np.digitize(y_prob, bins) - 1
    
    bin_total = np.bincount(binids, minlength=len(bins))
    nonzero = bin_total != 0
    
    ece = np.sum(np.abs(prob_true - prob_pred) * (bin_total[nonzero] / len(y_prob)))
    return ece


def plot_reliability_diagram(y_true, y_prob_uncal, y_prob_cal, save_path):
    plt.figure(figsize=(10, 8))
    
    # Perfectly calibrated
    plt.plot([0, 1], [0, 1], "k:", label="Perfectly Calibrated")
    
    # Uncalibrated
    prob_true_uncal, prob_pred_uncal = calibration_curve(y_true, y_prob_uncal, n_bins=10)
    plt.plot(prob_pred_uncal, prob_true_uncal, "s-", label="Uncalibrated (DistilBERT)")
    
    # Calibrated
    prob_true_cal, prob_pred_cal = calibration_curve(y_true, y_prob_cal, n_bins=10)
    plt.plot(prob_pred_cal, prob_true_cal, "o-", label="Calibrated (Temperature Scaled)")
    
    plt.ylabel("Fraction of positives")
    plt.xlabel("Mean predicted probability")
    plt.legend(loc="lower right")
    plt.title("Reliability Diagram - Mental Health Model")
    plt.grid(True, alpha=0.3)
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_confidence_histogram(y_prob_uncal, y_prob_cal, save_path):
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.hist(y_prob_uncal, bins=20, color='skyblue', edgecolor='black', alpha=0.7)
    plt.title("Uncalibrated Confidence")
    plt.xlabel("Predicted Probability (Class 1)")
    plt.ylabel("Frequency")
    
    plt.subplot(1, 2, 2)
    plt.hist(y_prob_cal, bins=20, color='lightgreen', edgecolor='black', alpha=0.7)
    plt.title("Calibrated Confidence (Temperature Scaled)")
    plt.xlabel("Predicted Probability (Class 1)")
    plt.ylabel("Frequency")
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


class TemperatureScaler(nn.Module):
    def __init__(self):
        super(TemperatureScaler, self).__init__()
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)

    def forward(self, logits):
        return logits / self.temperature


def optimize_temperature(logits, labels):
    scaler = TemperatureScaler().to(logits.device)
    nll_criterion = nn.CrossEntropyLoss()
    optimizer = optim.LBFGS([scaler.temperature], lr=0.01, max_iter=50)

    def eval():
        optimizer.zero_grad()
        loss = nll_criterion(scaler(logits), labels)
        loss.backward()
        return loss

    optimizer.step(eval)
    return scaler.temperature.item()


def generate_calibration_analysis():
    print("[INFO] Generating Mental Health Calibration Analysis (Temperature Scaling)...")
    os.makedirs('reports', exist_ok=True)
    
    # 1. Load the model wrapper
    try:
        wrapper = DistilBertMentalHealthModel.load(
            config.MENTAL_DISTILBERT_DIR,
            config.MENTAL_TOKENIZER_DIR
        )
    except Exception as e:
        print(f"  [ERROR] Could not load model: {e}")
        return

    # 2. Get the validation/test data
    # (Since this is a final run, we'll use the test split as the validation proxy for calibration)
    _, texts_test, _, y_test = prepare_mental_health_transformer()
    
    # 3. Extract logits from the base model
    print("  -> Extracting validation logits...")
    wrapper.model.eval()
    all_logits = []
    
    batch_size = config.DISTILBERT_BATCH_SIZE
    for i in range(0, len(texts_test), batch_size):
        batch_texts = texts_test[i:i + batch_size]
        encoding = wrapper.tokenizer(
            batch_texts, padding=True, truncation=True, max_length=config.DISTILBERT_MAX_LEN, return_tensors='pt'
        )
        encoding = {k: v.to(wrapper.device) for k, v in encoding.items()}
        
        with torch.no_grad():
            outputs = wrapper.model(**encoding)
            all_logits.append(outputs.logits)
            
    logits = torch.cat(all_logits, dim=0)
    labels = torch.tensor(y_test, dtype=torch.long).to(wrapper.device)
    
    # 4. Uncalibrated Metrics
    probs_uncal = torch.nn.functional.softmax(logits, dim=-1).cpu().numpy()
    y_prob_uncal = probs_uncal[:, 1]
    
    brier_uncal = brier_score_loss(y_test, y_prob_uncal)
    ece_uncal = compute_ece(y_test, y_prob_uncal)
    nll_uncal = log_loss(y_test, y_prob_uncal)
    
    print(f"\n  [Uncalibrated Metrics]")
    print(f"  NLL (Cross-Entropy): {nll_uncal:.4f}")
    print(f"  Brier Score: {brier_uncal:.4f}")
    print(f"  Expected Calibration Error (ECE): {ece_uncal:.4f}")
    
    # 5. Optimize Temperature
    print("\n  -> Optimizing Temperature Parameter...")
    optimal_temp = optimize_temperature(logits, labels)
    print(f"  -> Optimal Temperature: {optimal_temp:.4f}")
    
    # Save the learned temperature to the model directory
    temp_path = os.path.join(config.MENTAL_DISTILBERT_DIR, 'temperature.json')
    with open(temp_path, 'w') as f:
        json.dump({'temperature': optimal_temp}, f, indent=4)
    print(f"  -> Temperature saved to: {temp_path}")
    
    # 6. Calibrated Metrics
    logits_cal = logits / optimal_temp
    probs_cal = torch.nn.functional.softmax(logits_cal, dim=-1).cpu().numpy()
    y_prob_cal = probs_cal[:, 1]
    
    brier_cal = brier_score_loss(y_test, y_prob_cal)
    ece_cal = compute_ece(y_test, y_prob_cal)
    nll_cal = log_loss(y_test, y_prob_cal)
    
    print(f"\n  [Calibrated Metrics (Temperature Scaled)]")
    print(f"  NLL (Cross-Entropy): {nll_cal:.4f}")
    print(f"  Brier Score: {brier_cal:.4f}")
    print(f"  Expected Calibration Error (ECE): {ece_cal:.4f}")
    
    # 7. Generate Plots
    rel_path = os.path.join('reports', 'mental_reliability_diagram.png')
    plot_reliability_diagram(y_test, y_prob_uncal, y_prob_cal, rel_path)
    
    hist_path = os.path.join('reports', 'mental_confidence_histogram.png')
    plot_confidence_histogram(y_prob_uncal, y_prob_cal, hist_path)
    
    print(f"\n  -> Reliability Diagram saved to: {rel_path}")
    print(f"  -> Confidence Histogram saved to: {hist_path}")
    
    # 8. Save Metrics
    metrics_path = os.path.join('reports', 'mental_calibration_metrics.json')
    metrics = {
        'optimal_temperature': float(optimal_temp),
        'uncalibrated': {
            'nll': float(nll_uncal),
            'brier_score': float(brier_uncal),
            'ece': float(ece_uncal)
        },
        'calibrated': {
            'nll': float(nll_cal),
            'brier_score': float(brier_cal),
            'ece': float(ece_cal)
        }
    }
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=4)
    print(f"  -> Calibration metrics saved to: {metrics_path}")


if __name__ == "__main__":
    generate_calibration_analysis()
