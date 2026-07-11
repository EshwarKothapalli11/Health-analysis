"""
app.py — Streamlit interface for HealthSense AI.
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import plotly.graph_objects as go

# Add current directory to path to resolve imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from src.fusion.fusion_engine import HealthFusionEngine
from src.evaluation.explainability import get_top_influential_features, get_top_influential_tokens

# Set Streamlit Page Configuration
st.set_page_config(
    page_title="HealthSense AI — Multi-Modal Health Assessment",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Sleek Styling
st.markdown("""
<style>
    .report-title {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #2b6cb0 0%, #6b46c1 50%, #2c7a7b 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .report-subtitle {
        font-size: 1.1rem;
        color: #4A5568;
        margin-bottom: 2rem;
    }
    .score-container {
        padding: 24px;
        border-radius: 20px;
        background: rgba(255, 255, 255, 0.9);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(0, 0, 0, 0.1);
        text-align: center;
        margin-bottom: 20px;
        box-shadow: 0 4px 20px rgba(99, 150, 210, 0.1);
    }
    .recommendation-card {
        padding: 15px;
        border-radius: 12px;
        background: #f8fafc;
        border-left: 5px solid #4a90d9;
        margin-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

# Helper Input Processors
def _prepare_diabetes_input(scaler, *values):
    features = np.array(values, dtype=np.float32).reshape(1, -1)
    features_scaled = scaler.transform(features)
    return features_scaled

def _prepare_heart_input(scaler, age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal):
    raw_dict = {
        'age': float(age),
        'sex': 1.0 if sex == "Male" else 0.0,
        'cp': float({"Typical Angina": 1, "Atypical Angina": 2, "Non-Anginal": 3, "Asymptomatic": 4}.get(cp, 1)),
        'trestbps': float(trestbps),
        'chol': float(chol),
        'fbs': 1.0 if fbs else 0.0,
        'restecg': float({"Normal": 0, "ST-T Abnormality": 1, "LV Hypertrophy": 2}.get(restecg, 0)),
        'thalach': float(thalach),
        'exang': 1.0 if exang else 0.0,
        'oldpeak': float(oldpeak),
        'slope': float({"Up": 1, "Flat": 2, "Down": 3}.get(slope, 1)),
        'ca': float(ca),
        'thal': float({"Normal": 3, "Fixed Defect": 6, "Reversable Defect": 7}.get(thal, 3))
    }

    feature_names = [
        'age', 'trestbps', 'chol', 'thalach', 'oldpeak',
        'sex_1',
        'cp_2', 'cp_3', 'cp_4',
        'fbs_1',
        'restecg_1', 'restecg_2',
        'exang_1',
        'slope_2', 'slope_3',
        'ca_1.0', 'ca_2.0', 'ca_3.0',
        'thal_6.0', 'thal_7.0'
    ]
    
    input_array = np.zeros(len(feature_names), dtype=np.float32)

    for i, col in enumerate(feature_names):
        if col in raw_dict:
            input_array[i] = raw_dict[col]
        elif '_' in col:
            try:
                base_feat, val = col.rsplit('_', 1)
                if base_feat in raw_dict and raw_dict[base_feat] == float(val):
                    input_array[i] = 1.0
            except ValueError:
                pass

    features_scaled = scaler.transform(input_array.reshape(1, -1))
    return features_scaled

def _prepare_mental_input(tokenizer, text):
    from src.data.preprocess_text import clean_text, texts_to_padded
    cleaned = clean_text(text)
    padded = texts_to_padded([cleaned], tokenizer, maxlen=config.MAX_TEXT_LEN)
    return padded

# Cache Model Loading for Fast Response
@st.cache_resource
def load_assets():
    # Diabetes & Heart: XGBoost (pickle)
    with open(os.path.join(config.MODELS_DIR, 'diabetes_best.pkl'), 'rb') as f:
        diabetes_model = pickle.load(f)
    with open(os.path.join(config.MODELS_DIR, 'heart_best.pkl'), 'rb') as f:
        heart_model = pickle.load(f)
    # Mental: Keras LSTM (.h5)
    mental_model = tf.keras.models.load_model(os.path.join(config.MODELS_DIR, 'mental_best.h5'), compile=False)

    with open(os.path.join(config.SCALERS_DIR, 'diabetes_scaler.pkl'), 'rb') as f:
        diabetes_scaler = pickle.load(f)
    with open(os.path.join(config.SCALERS_DIR, 'heart_scaler.pkl'), 'rb') as f:
        heart_scaler = pickle.load(f)
    with open(os.path.join(config.SCALERS_DIR, 'mental_tokenizer.pkl'), 'rb') as f:
        tokenizer = pickle.load(f)

    return (
        diabetes_model, heart_model, mental_model,
        diabetes_scaler, heart_scaler, tokenizer
    )

# Page Layout
st.markdown('<div class="report-title">🏥 HealthSense AI</div>', unsafe_allow_html=True)
st.markdown('<div class="report-subtitle">Multi-Modal Health Risk Assessment Engine Powered by Deep Learning</div>', unsafe_allow_html=True)

# Try loading assets
try:
    diabetes_model, heart_model, mental_model, diabetes_scaler, heart_scaler, tokenizer = load_assets()
    fusion_engine = HealthFusionEngine()
    load_success = True
except Exception as e:
    st.error(f"Failed to load models or preprocessors. Please check if your model files are located inside the `/models` directory. Error: {e}")
    load_success = False

if load_success:
    # Sidebar Configuration
    st.sidebar.header("⚙️ Fusion Engine Weights")
    w_diabetes = st.sidebar.slider("Diabetes Weight", 0.0, 1.0, config.FUSION_WEIGHT_DIABETES, 0.05)
    w_heart = st.sidebar.slider("Heart Disease Weight", 0.0, 1.0, config.FUSION_WEIGHT_HEART, 0.05)
    w_mental = st.sidebar.slider("Mental Health Weight", 0.0, 1.0, config.FUSION_WEIGHT_MENTAL, 0.05)
    
    st.sidebar.markdown("---")
    st.sidebar.header("🧠 Mental Health Amplification")
    alpha = st.sidebar.slider("Amplification Alpha", 0.0, 0.3, config.MENTAL_AMPLIFICATION_ALPHA, 0.01)
    m_threshold = st.sidebar.slider("Stress Threshold", 0.1, 0.9, 0.50, 0.05)

    # 4-Tab Main Interface
    tab_phys, tab_ment, tab_rep, tab_ins = st.tabs([
        "📋 Tabular Indicators (Physical)", 
        "🧠 Clinical Text (Mental)", 
        "📊 Unified Assessment Report", 
        "🔍 Explainability & Architecture"
    ])

    # --- TAB 1: Tabular Indicators ---
    with tab_phys:
        st.subheader("Physical Diagnostic & Laboratory Values")
        col1, col2 = st.columns(2)
        
        with col1:
            st.info("🩸 Diabetes Risk Indicators (PIMA Dataset)")
            glucose = st.slider("Plasma Glucose Concentration (mg/dL)", 0, 200, 120)
            bp = st.slider("Diastolic Blood Pressure (mm Hg)", 0, 120, 70)
            skin = st.slider("Triceps Skin Fold Thickness (mm)", 0, 99, 20)
            insulin = st.slider("2-Hour Serum Insulin (mu U/ml)", 0, 846, 79)
            bmi = st.slider("Body Mass Index (weight in kg/(height in m)^2)", 0.0, 67.1, 32.0, 0.1)
            dpf = st.slider("Diabetes Pedigree Function", 0.078, 2.42, 0.3725, 0.001)
            age_d = st.slider("Age (Diabetes Panel)", 21, 120, 33)
            pregnancies = st.slider("Pregnancies", 0, 17, 1)

        with col2:
            st.info("❤️ Heart Disease Indicators (Cleveland Dataset)")
            age_h = st.slider("Age (Heart Panel)", 29, 77, 54)
            sex = st.selectbox("Sex", ["Male", "Female"])
            cp = st.selectbox("Chest Pain Type (CP)", ["Typical Angina", "Atypical Angina", "Non-Anginal", "Asymptomatic"])
            trestbps = st.slider("Resting Blood Pressure (mm Hg)", 94, 200, 130)
            chol = st.slider("Serum Cholesterol (mg/dL)", 126, 564, 240)
            fbs = st.checkbox("Fasting Blood Sugar > 120 mg/dL", value=False)
            restecg = st.selectbox("Resting ECG", ["Normal", "ST-T Abnormality", "LV Hypertrophy"])
            thalach = st.slider("Maximum Heart Rate Achieved (bpm)", 71, 202, 150)
            exang = st.checkbox("Exercise Induced Angina", value=False)
            oldpeak = st.slider("ST Depression Induced by Exercise (Oldpeak)", 0.0, 6.2, 1.0, 0.1)
            slope = st.selectbox("Slope of the Peak Exercise ST Segment", ["Up", "Flat", "Down"])
            ca = st.slider("Number of Major Vessels (0-3)", 0, 3, 0)
            thal = st.selectbox("Thalassemia", ["Normal", "Fixed Defect", "Reversable Defect"])

    # --- TAB 2: Clinical Text ---
    with tab_ment:
        st.subheader("Patient Clinical Narrative Assessment")
        st.info("✍️ Describe your feelings, mood, or stressors below. The LSTM model analyzes sentiment patterns correlating with stress and depression.")
        
        mental_text = st.text_area(
            "Describe your current state of mind / stressors:",
            value="I have been feeling very down lately. Work has been extremely stressful and I find myself struggling to sleep most nights. I feel exhausted and constantly anxious about the future.",
            height=200
        )
        
        st.write(f"Character Count: {len(mental_text)}")

    # --- TAB 3: Unified Assessment Report ---
    with tab_rep:
        st.subheader("Integrated Multi-Modal Diagnostics")
        
        if st.button("🚀 Run Comprehensive Diagnostic Analysis", type="primary"):
            with st.spinner("Processing clinical inputs and computing composite risks..."):
                # Prepare inputs
                d_input = _prepare_diabetes_input(diabetes_scaler, pregnancies, glucose, bp, skin, insulin, bmi, dpf, age_d)
                h_input = _prepare_heart_input(heart_scaler, age_h, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal)
                
                # Predict Risks — XGBoost for tabular, Keras for text
                d_prob = float(diabetes_model.predict_proba(d_input)[0, 1])
                h_prob = float(heart_model.predict_proba(h_input)[0, 1])
                
                if mental_text and len(mental_text.strip()) >= 5:
                    m_input = _prepare_mental_input(tokenizer, mental_text)
                    m_prob = float(mental_model.predict(m_input, verbose=0)[0][0])
                else:
                    m_prob = 0.0

                # Apply amplification and fusion
                result = fusion_engine.fuse(
                    d_prob, h_prob, m_prob,
                    w_diabetes=w_diabetes, w_heart=w_heart, w_mental=w_mental,
                    m_threshold=m_threshold
                )

                # Store result in session state
                st.session_state['report_run'] = True
                st.session_state['d_prob'] = d_prob
                st.session_state['h_prob'] = h_prob
                st.session_state['m_prob'] = m_prob
                st.session_state['result'] = result
                st.session_state['d_input'] = d_input
                st.session_state['h_input'] = h_input
                if mental_text and len(mental_text.strip()) >= 5:
                    st.session_state['m_input'] = m_input
                else:
                    st.session_state['m_input'] = None

        if st.session_state.get('report_run', False):
            result = st.session_state['result']
            c_score = result['composite_score']
            tier = result['risk_tier']
            summary = result['health_summary']
            recs = result['recommendations']

            # Tier Color-coding
            t_color = "#f56565" if tier in ["High Risk", "Critical"] else ("#ed8936" if tier == "Moderate Risk" else "#48bb78")

            col_res1, col_res2 = st.columns([1, 1.5])
            
            with col_res1:
                st.markdown(f"""
                <div class="score-container" style="border-top: 8px solid {t_color};">
                    <h3 style="color: #1a3a7a; font-weight: 700; margin:0;">Composite Health Risk Score</h3>
                    <h1 style="font-size: 4rem; margin: 10px 0; color: {t_color};">{c_score}<span style="font-size: 1.5rem; color: #718096;"> / 100</span></h1>
                    <p style="font-size: 1.3rem; margin:0;">Overall Category: <strong style="color: {t_color};">{tier}</strong></p>
                </div>
                """, unsafe_allow_html=True)
                
                # Radar Chart
                st.write("📊 Risk Matrix")
                categories = ['Diabetes Risk', 'Heart Disease Risk', 'Mental Health Risk']
                fig = go.Figure()
                fig.add_trace(go.Scatterpolar(
                    r=[result['diabetes_risk_pct'], result['heart_risk_pct'], result['mental_confidence_pct']],
                    theta=categories,
                    fill='toself',
                    fillcolor='rgba(99, 150, 237, 0.40)',
                    line=dict(color='#4a90d9', width=2),
                    name='Risk %'
                ))
                fig.update_layout(
                    polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                    showlegend=False,
                    margin=dict(l=40, r=40, t=40, b=40),
                    height=280
                )
                st.plotly_chart(fig, use_container_width=True)

            with col_res2:
                st.markdown(f"#### 📄 Clinical Summary")
                st.write(summary)
                
                st.markdown("#### 🩺 Actions & Medical Recommendations")
                for rec in recs:
                    st.markdown(f"""
                    <div class="recommendation-card">
                        {rec}
                    </div>
                    """, unsafe_allow_html=True)

                # Export Report
                report_html = f"""
                <html>
                    <body style="font-family: Arial, sans-serif; padding: 25px; max-width: 800px; margin: auto; border: 1px solid #e2e8f0; border-radius: 12px;">
                        <h1 style="color: #2b6cb0; text-align: center;">HealthSense AI — Health Assessment Report</h1>
                        <hr style="border: 1px solid #e2e8f0;">
                        <h3 style="color: #2d3748;">1. Patient Health Profile</h3>
                        <p><strong>Composite Health Risk Score:</strong> {c_score} / 100</p>
                        <p><strong>Risk Tier:</strong> <span style="color: {t_color}; font-weight: bold;">{tier}</span></p>
                        <div style="background-color: #f7fafc; padding: 15px; border-left: 5px solid {t_color}; border-radius: 6px; margin-bottom: 20px;">
                            {summary}
                        </div>
                        <h3 style="color: #2d3748;">2. Specific Risk Breakdown</h3>
                        <ul>
                            <li><strong>Diabetes Risk (Adjusted):</strong> {result['diabetes_risk_pct']}%</li>
                            <li><strong>Heart Disease Risk (Adjusted):</strong> {result['heart_risk_pct']}%</li>
                            <li><strong>Mental Health Risk:</strong> {result['mental_confidence_pct']}% ({result['mental_status']})</li>
                        </ul>
                        <h3 style="color: #2d3748;">3. Actions & Recommendations</h3>
                        <ul>
                            {"".join(f"<li style='margin-bottom: 8px;'>{r}</li>" for r in recs)}
                        </ul>
                        <hr style="border: 1px solid #e2e8f0;">
                        <p style="font-size: 0.8rem; color: #a0aec0; text-align: center;">
                            Disclaimer: Generated by AI. NOT a medical diagnosis. Consult a doctor.
                        </p>
                    </body>
                </html>
                """
                
                st.download_button(
                    label="📥 Download Clinical Report (HTML)",
                    data=report_html,
                    file_name="healthsense_diagnostic_report.html",
                    mime="text/html"
                )
        else:
            st.info("Run the diagnostic assessment above to generate your health profile report.")

    # --- TAB 4: Explainability & Insights ---
    with tab_ins:
        st.subheader("Model Explainability & Diagnostic Insights")
        
        if st.session_state.get('report_run', False):
            col_exp1, col_exp2 = st.columns(2)
            
            with col_exp1:
                st.markdown("#### 🧬 Tabular Saliency: Diabetes Model")
                st.caption("Feature importance scores showing which laboratory values most influenced the prediction.")
                
                # Diabetes features
                d_features = config.DIABETES_COLUMNS[:-1]
                saliency_data = get_top_influential_features(
                    diabetes_model, 
                    st.session_state['d_input'], 
                    d_features, 
                    top_n=5
                )
                
                if saliency_data:
                    df_sal = pd.DataFrame(saliency_data)
                    df_sal = df_sal.sort_values(by="score", ascending=True)
                    
                    fig_sal = go.Figure(go.Bar(
                        x=df_sal["score"],
                        y=df_sal["feature"],
                        orientation='h',
                        marker=dict(color='#4a90d9')
                    ))
                    fig_sal.update_layout(
                        margin=dict(l=20, r=20, t=20, b=20),
                        height=250,
                        xaxis_title="Feature Importance"
                    )
                    st.plotly_chart(fig_sal, use_container_width=True)
                else:
                    st.write("Saliency data unavailable.")

            with col_exp2:
                st.markdown("#### ✍️ Text Saliency: Mental Health Model")
                st.caption("Highlighted words indicate key linguistic features influencing the LSTM classifier.")
                
                if st.session_state['m_input'] is not None:
                    # Get influential tokens
                    top_tokens = get_top_influential_tokens(
                        tokenizer, 
                        st.session_state['m_input'], 
                        mental_model, 
                        top_n=5
                    )
                    
                    # Highlight words in clean text
                    from src.data.preprocess_text import clean_text
                    cleaned = clean_text(mental_text)
                    words = cleaned.split()
                    highlighted_words = []
                    
                    for w in words:
                        if w.lower() in [t.lower() for t in top_tokens]:
                            highlighted_words.append(f"<span style='background-color: #ffcccc; padding: 2px 4px; border-radius: 4px; font-weight: bold; border-bottom: 2px solid #f56565;'>{w}</span>")
                        else:
                            highlighted_words.append(w)
                    
                    st.markdown(f"""
                    <div style="background-color: #f7fafc; padding: 15px; border-radius: 8px; border: 1px solid #e2e8f0; line-height: 1.8;">
                        {" ".join(highlighted_words)}
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.write("Please write a longer clinical description in the text tab to enable saliency highlighting.")
            
            st.markdown("---")
        
        # Architecture explanation
        st.markdown("#### 🏛️ HealthSense AI System Architecture")
        st.write("The platform combines individual deep learning classifiers through a multi-modal late fusion pipeline:")
        st.markdown("""
        * **Diabetes Model:** XGBoost gradient-boosted tree ensemble trained on clinical features.
        * **Heart Disease Model:** XGBoost classifier with regularization on one-hot encoded categorical features.
        * **Mental Health Model:** LSTM Recurrent Neural Network for sequential pattern extraction from medical narratives.
        * **Fusion Engine:** Synthesizes predictions, applies cross-modal risk amplification (simulating the somatic impact of stress on cardiovascular status), and issues behavioral guidelines.
        """)
else:
    st.info("System not initialized. Please ensure the models and preprocessors are in the `models/` directory.")
