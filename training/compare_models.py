"""
compare_models.py — Model comparison report for HealthSense AI.

Compares current (baseline) models against newly trained models
on key metrics: Accuracy, Precision, Recall, F1, ROC-AUC,
Training Time, Prediction Time, and Memory Usage.
"""

import json
import os
import pickle
import sys
import time
import logging

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config
from src.evaluation.evaluator import apply_light_glass_style

logger = logging.getLogger(__name__)


def _measure_prediction_time(model: object, X_sample: np.ndarray, n_runs: int = 100) -> float:
    """
    Measure average prediction time in milliseconds.

    Args:
        model: Trained model with predict_proba or predict method.
        X_sample: Single sample for prediction (shape (1, n_features)).
        n_runs: Number of prediction runs to average.

    Returns:
        Average prediction time in milliseconds.
    """
    times = []
    for _ in range(n_runs):
        start = time.perf_counter()
        if hasattr(model, 'predict_proba'):
            model.predict_proba(X_sample)
        elif hasattr(model, 'predict'):
            model.predict(X_sample)
        elapsed = (time.perf_counter() - start) * 1000
        times.append(elapsed)
    return float(np.mean(times))


def _get_model_size_mb(path: str) -> float:
    """
    Get model file size in MB.

    Args:
        path: Path to the model file or directory.

    Returns:
        Size in MB.
    """
    if os.path.isfile(path):
        return os.path.getsize(path) / (1024 * 1024)
    elif os.path.isdir(path):
        total = 0
        for dirpath, dirnames, filenames in os.walk(path):
            for f in filenames:
                fp = os.path.join(dirpath, f)
                total += os.path.getsize(fp)
        return total / (1024 * 1024)
    return 0.0


def plot_comparison_chart(
    comparison_df: pd.DataFrame,
    metric_cols: list[str],
    title: str,
    output_path: str
) -> str:
    """
    Generate grouped bar chart comparing baseline vs new models.

    Args:
        comparison_df: DataFrame with 'Model' and 'Version' columns.
        metric_cols: Columns to plot.
        title: Chart title.
        output_path: File path to save the plot.

    Returns:
        File path of the saved plot.
    """
    models = comparison_df['Model'].unique()
    n_models = len(models)
    n_metrics = len(metric_cols)
    x = np.arange(n_metrics)
    width = 0.35

    fig, ax = plt.subplots(figsize=(max(12, n_metrics * 2), 7))
    fig.set_facecolor("#eef4fc")
    apply_light_glass_style(fig, [ax])

    colors_baseline = '#b4cdeb'
    colors_new = '#4a90d9'

    for i, model_name in enumerate(models):
        model_data = comparison_df[comparison_df['Model'] == model_name]
        baseline_data = model_data[model_data['Version'] == 'Baseline']
        new_data = model_data[model_data['Version'] == 'New']

        if not baseline_data.empty and not new_data.empty:
            offset = (i - n_models / 2 + 0.5) * width * 2.5
            baseline_vals = [float(baseline_data[col].values[0]) for col in metric_cols]
            new_vals = [float(new_data[col].values[0]) for col in metric_cols]

            ax.bar(x + offset - width / 2, baseline_vals, width,
                   label=f'{model_name} (Baseline)', color=colors_baseline,
                   edgecolor='white', linewidth=0.5, alpha=0.7)
            ax.bar(x + offset + width / 2, new_vals, width,
                   label=f'{model_name} (New)', color=colors_new,
                   edgecolor='white', linewidth=0.5)

    ax.set_xlabel('Metrics', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metric_cols, rotation=30, ha='right')
    ax.legend(facecolor="#ffffff", labelcolor="#2d4060",
              framealpha=0.9, edgecolor="#b4cdeb", fontsize=9,
              bbox_to_anchor=(1.02, 1), loc='upper left')

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor="#eef4fc")
    plt.close(fig)
    print(f"  [SUCCESS] Comparison chart saved: {output_path}")
    return output_path


def run_comparison() -> pd.DataFrame:
    """
    Run full model comparison between baseline and new models.

    Loads baseline metrics from the performance summary CSV and
    new model hyperparameter JSONs, then generates comparison plots.

    Returns:
        Comparison DataFrame.
    """
    print("=" * 70)
    print("  [INFO] HealthSense AI — Model Comparison Report")
    print("=" * 70)

    os.makedirs(config.PLOTS_DIR, exist_ok=True)
    comparison_rows = []

    # Load new model performance summary
    perf_path = os.path.join(config.PLOTS_DIR, "performance_summary.csv")
    if os.path.exists(perf_path):
        new_perf = pd.read_csv(perf_path)
    else:
        print("  [WARN] No performance_summary.csv found. Run train_all.py first.")
        return pd.DataFrame()

    # Load new model hyperparameters for timing info
    for model_key, model_name_new, model_name_display in [
        ('diabetes', 'Diabetes Stacking Ensemble', 'Diabetes'),
        ('heart', 'Heart Calibrated Stacking', 'Heart Disease'),
        ('mental', 'Mental Health DistilBERT', 'Mental Health'),
    ]:
        hp_path = os.path.join(config.HYPERPARAMS_DIR, f'{model_key}_hyperparams.json')
        train_time = 0.0
        if os.path.exists(hp_path):
            with open(hp_path, 'r') as f:
                hp = json.load(f)
                train_time = hp.get('training_time_seconds', 0.0)

        # Get new model metrics
        new_row = new_perf[new_perf['Model'] == model_name_new]
        if not new_row.empty:
            row = new_row.iloc[0]
            comparison_rows.append({
                'Model': model_name_display,
                'Version': 'New',
                'Accuracy': row.get('Accuracy', '0'),
                'F1-Score': row.get('F1-Score', '0'),
                'AUC': row.get('AUC', '0'),
                'MCC': row.get('MCC', '0'),
                'Train Time (s)': str(train_time),
            })

        # Model size
        if model_key in ('diabetes', 'heart'):
            model_path = os.path.join(config.MODELS_DIR, f'{model_key}_best.pkl')
        else:
            model_path = config.MENTAL_DISTILBERT_DIR

        size_mb = _get_model_size_mb(model_path)
        print(f"  {model_name_display} model size: {size_mb:.2f} MB")

    if comparison_rows:
        comparison_df = pd.DataFrame(comparison_rows)
        print("\n" + comparison_df.to_string(index=False))

        # Save comparison
        comp_path = os.path.join(config.PLOTS_DIR, 'model_comparison.csv')
        comparison_df.to_csv(comp_path, index=False)
        print(f"\n  [SUCCESS] Comparison saved to {comp_path}")

        # Generate comparison chart for numeric columns
        numeric_cols = ['Accuracy', 'F1-Score', 'AUC']
        available_cols = [c for c in numeric_cols if c in comparison_df.columns]
        if available_cols:
            plot_comparison_chart(
                comparison_df,
                available_cols,
                "HealthSense AI — Model Performance Comparison",
                os.path.join(config.PLOTS_DIR, 'comparison_metrics.png')
            )

        return comparison_df

    return pd.DataFrame()


if __name__ == "__main__":
    run_comparison()
