import os
import sys
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config
from src.data.preprocess_text import prepare_mental_health_transformer
from training.models.mental_model import DistilBertMentalHealthModel

def generate_error_analysis():
    print("[INFO] Generating Mental Health Error Analysis Report...")
    os.makedirs('reports', exist_ok=True)
    
    # 1. Load the best saved model and tokenizer
    try:
        model = DistilBertMentalHealthModel.load(
            config.MENTAL_DISTILBERT_DIR,
            config.MENTAL_TOKENIZER_DIR
        )
        print("  -> Model loaded successfully.")
    except Exception as e:
        print(f"  [ERROR] Could not load model: {e}")
        return

    # 2. Get the validation/test data
    _, texts_test, _, y_test = prepare_mental_health_transformer()
    
    # 3. Predict probabilities and labels
    print("  -> Predicting on test set...")
    probs = model.predict_proba(texts_test)
    preds = np.argmax(probs, axis=1)
    
    # 4. Find incorrect predictions
    incorrect_indices = np.where(preds != y_test)[0]
    print(f"  -> Found {len(incorrect_indices)} incorrect predictions out of {len(y_test)}.")
    
    results = []
    for idx in incorrect_indices:
        text = texts_test[idx]
        true_label = int(y_test[idx])
        pred_label = int(preds[idx])
        pred_prob = float(probs[idx][pred_label]) # Confidence in the incorrect prediction
        
        results.append({
            'Original_Text': text,
            'True_Label': true_label,
            'Predicted_Label': pred_label,
            'Prediction_Probability': pred_prob
        })
        
    df_errors = pd.DataFrame(results)
    
    # 5. Sort by highest confidence incorrect prediction
    if not df_errors.empty:
        df_errors = df_errors.sort_values(by='Prediction_Probability', ascending=False)
        
        # Save all errors
        full_report_path = os.path.join('reports', 'mental_error_analysis.csv')
        df_errors.to_csv(full_report_path, index=False)
        print(f"  -> Full error analysis saved to: {full_report_path}")
        
        # Save top 50
        top_50_path = os.path.join('reports', 'mental_error_analysis_top50.csv')
        df_errors.head(50).to_csv(top_50_path, index=False)
        print(f"  -> Top 50 highest-confidence errors saved to: {top_50_path}")
    else:
        print("  -> No errors found (100% accuracy).")

if __name__ == "__main__":
    generate_error_analysis()
