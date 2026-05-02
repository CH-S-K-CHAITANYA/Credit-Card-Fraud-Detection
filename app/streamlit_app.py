"""
Streamlit Dashboard for Credit Card Fraud Detection
Run: streamlit run app/streamlit_app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# ─── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🔐",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ───────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0d1117; }
    .stApp { background-color: #0d1117; color: #e6edf3; }
    
    .metric-card {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
    }
    .metric-value {
        font-size: 2.2rem;
        font-weight: 600;
        color: #a78bfa;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #8b949e;
        margin-top: 4px;
    }
    
    .fraud-alert {
        background: #2d1414;
        border: 1px solid #ff6b6b;
        border-left: 4px solid #ff6b6b;
        border-radius: 8px;
        padding: 1rem;
        color: #ff6b6b;
        font-weight: 600;
    }
    .legit-alert {
        background: #0d2318;
        border: 1px solid #4ecdc4;
        border-left: 4px solid #4ecdc4;
        border-radius: 8px;
        padding: 1rem;
        color: #4ecdc4;
        font-weight: 600;
    }
    
    h1, h2, h3 { color: #e6edf3 !important; }
    .stSidebar { background-color: #161b22; }
    
    div[data-testid="stMetricValue"] { color: #a78bfa; }
</style>
""", unsafe_allow_html=True)

# ─── Load models ──────────────────────────────────────────────
@st.cache_resource
def load_models():
    try:
        rf  = joblib.load('models/random_forest.pkl')
        xgb = joblib.load('models/xgboost_model.pkl')
        sc  = joblib.load('models/scaler.pkl')
        return rf, xgb, sc, True
    except FileNotFoundError:
        return None, None, None, False

rf_model, xgb_model, scaler, models_loaded = load_models()

# ─── Sidebar ──────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/shield.png", width=80)
    st.title("🔐 Fraud Detector")
    st.markdown("---")
    
    page = st.radio(
        "Navigate",
        ["📊 Dashboard", "🔍 Analyze Dataset", "🚨 Live Prediction", "📈 Model Performance"]
    )
    
    st.markdown("---")
    st.markdown("**Model Status**")
    if models_loaded:
        st.success("✅ Models Loaded")
    else:
        st.warning("⚠️ Run main.py first to train models")
    
    st.markdown("---")
    st.caption("Credit Card Fraud Detection System")
    st.caption("Built with Python + Scikit-learn + XGBoost")

# ─── Helper ───────────────────────────────────────────────────
def set_dark_style():
    plt.rcParams.update({
        'figure.facecolor': '#0d1117',
        'axes.facecolor': '#161b22',
        'axes.edgecolor': '#30363d',
        'text.color': '#e6edf3',
        'axes.labelcolor': '#e6edf3',
        'xtick.color': '#8b949e',
        'ytick.color': '#8b949e',
        'grid.color': '#21262d',
    })

# ─── Page: Dashboard ──────────────────────────────────────────
if page == "📊 Dashboard":
    st.title("🔐 Credit Card Fraud Detection System")
    st.markdown("##### Real-time transaction monitoring powered by Machine Learning")
    st.markdown("---")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">284,807</div>
            <div class="metric-label">Total Transactions</div>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value" style="color:#ff6b6b">492</div>
            <div class="metric-label">Fraud Cases</div>
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value" style="color:#4ecdc4">0.172%</div>
            <div class="metric-label">Fraud Rate</div>
        </div>""", unsafe_allow_html=True)
    with col4:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value" style="color:#ffd93d">~99.9%</div>
            <div class="metric-label">Model Accuracy</div>
        </div>""", unsafe_allow_html=True)
    
    st.markdown("---")
    st.subheader("How This System Works")
    
    cols = st.columns(5)
    steps = [
        ("1️⃣", "Input", "Transaction data"),
        ("2️⃣", "Clean", "Remove noise"),
        ("3️⃣", "Features", "Engineer patterns"),
        ("4️⃣", "Model", "XGBoost predicts"),
        ("5️⃣", "Alert", "Fraud or Legit"),
    ]
    for col, (icon, title, desc) in zip(cols, steps):
        with col:
            st.markdown(f"""
            <div style="text-align:center; padding:1rem; background:#161b22;
                        border-radius:8px; border:1px solid #30363d;">
                <div style="font-size:1.8rem">{icon}</div>
                <div style="font-weight:600; color:#e6edf3; margin:0.5rem 0">{title}</div>
                <div style="font-size:0.8rem; color:#8b949e">{desc}</div>
            </div>""", unsafe_allow_html=True)

# ─── Page: Analyze Dataset ────────────────────────────────────
elif page == "🔍 Analyze Dataset":
    st.title("🔍 Dataset Analysis")
    
    uploaded = st.file_uploader("Upload creditcard.csv", type=['csv'])
    
    if uploaded:
        df = pd.read_csv(uploaded)
        
        st.subheader("Dataset Preview")
        st.dataframe(df.head(10), use_container_width=True)
        
        col1, col2, col3 = st.columns(3)
        col1.metric("Rows", f"{df.shape[0]:,}")
        col2.metric("Columns", df.shape[1])
        col3.metric("Fraud %", f"{df['Class'].mean()*100:.3f}%")
        
        set_dark_style()
        
        # Class distribution
        st.subheader("Class Distribution")
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        counts = df['Class'].value_counts()
        axes[0].bar(['Legitimate', 'Fraud'], counts.values,
                    color=['#4ecdc4', '#ff6b6b'], edgecolor='none')
        axes[0].set_title('Transaction Count', color='#e6edf3')
        axes[1].pie(counts.values, labels=['Legitimate', 'Fraud'],
                    colors=['#4ecdc4', '#ff6b6b'], autopct='%1.2f%%',
                    textprops={'color': '#e6edf3'})
        axes[1].set_title('Proportions', color='#e6edf3')
        fig.patch.set_facecolor('#0d1117')
        st.pyplot(fig)
        plt.close()
        
        # Amount distribution
        st.subheader("Amount Distribution by Class")
        fig, ax = plt.subplots(figsize=(12, 4))
        log_amount = np.log1p(df['Amount'])
        ax.hist(log_amount[df['Class']==0], bins=60, alpha=0.7,
                color='#4ecdc4', label='Legitimate', density=True)
        ax.hist(log_amount[df['Class']==1], bins=60, alpha=0.7,
                color='#ff6b6b', label='Fraud', density=True)
        ax.set_xlabel('Log(Amount + 1)')
        ax.set_title('Log Amount Distribution', color='#e6edf3')
        ax.legend()
        ax.grid(True, alpha=0.2)
        fig.patch.set_facecolor('#0d1117')
        st.pyplot(fig)
        plt.close()
        
        # Correlation heatmap (top features)
        st.subheader("Feature Correlations with Fraud")
        corr = df.corrwith(df['Class']).abs().sort_values(ascending=False).head(15)
        fig, ax = plt.subplots(figsize=(12, 4))
        colors = ['#ff6b6b' if v > 0.1 else '#a78bfa' for v in corr.values]
        ax.bar(corr.index, corr.values, color=colors, edgecolor='none')
        ax.set_xticklabels(corr.index, rotation=45, ha='right')
        ax.set_ylabel('|Correlation with Class|')
        ax.set_title('Top Feature Correlations with Fraud', color='#e6edf3')
        ax.grid(True, axis='y', alpha=0.2)
        fig.patch.set_facecolor('#0d1117')
        st.pyplot(fig)
        plt.close()
    else:
        st.info("👆 Upload the creditcard.csv file from Kaggle to see EDA charts")

# ─── Page: Live Prediction ────────────────────────────────────
elif page == "🚨 Live Prediction":
    st.title("🚨 Live Transaction Predictor")

    if not models_loaded:
        st.error("Please run main.py first to train and save models.")
        st.stop()

    # ── Derive expected features directly from the scaler ──────
    expected_cols = list(scaler.feature_names_in_)   # ground truth from training

    st.subheader("Enter Transaction Details")
    col1, col2 = st.columns(2)

    with col1:
        amount = st.number_input("Transaction Amount ($)", 0.01, 50000.0, 150.0)
        hour   = st.slider("Hour of Day", 0, 23, 14)
        model_choice = st.radio("Model", ["XGBoost", "Random Forest"])

    with col2:
        st.markdown("**Adjust PCA Features (V1–V28)**")
        st.caption("Default 0.0 = typical transaction. Negative values often indicate fraud.")
        
        # Dynamically render sliders for all V-features the scaler knows about
        v_vals = {}
        v_cols_in_model = [c for c in expected_cols if c.startswith('V')]
        
        # Show sliders in two sub-columns so they don't overflow
        sub1, sub2 = st.columns(2)
        for i, vcol in enumerate(v_cols_in_model):
            target_col = sub1 if i % 2 == 0 else sub2
            v_vals[vcol] = target_col.number_input(
                vcol, min_value=-10.0, max_value=10.0,
                value=0.0, step=0.1, key=f"inp_{vcol}"
            )

    if st.button("🔍 Analyze Transaction", use_container_width=True):

        # Build the transaction dict using engineered feature names
        transaction = {}
        for col in expected_cols:
            if col == 'Amount_log':
                transaction[col] = np.log1p(amount)
            elif col == 'Hour':
                transaction[col] = float(hour)
            elif col in v_vals:
                transaction[col] = v_vals[col]
            else:
                transaction[col] = 0.0   # safe default for anything unexpected

        try:
            df_t = pd.DataFrame([transaction])[expected_cols]  # enforce column order

            df_scaled = pd.DataFrame(
                scaler.transform(df_t),
                columns=expected_cols
            )

            model  = xgb_model if model_choice == "XGBoost" else rf_model
            pred   = model.predict(df_scaled)[0]
            prob   = model.predict_proba(df_scaled)[0][1]

            st.markdown("---")
            st.subheader("Prediction Result")

            col1, col2, col3 = st.columns(3)
            col1.metric("Verdict",    "⚠️ FRAUD" if pred == 1 else "✅ LEGIT")
            col2.metric("Fraud Prob", f"{prob:.2%}")
            col3.metric("Risk",
                "CRITICAL" if prob >= 0.8 else
                "HIGH"     if prob >= 0.5 else
                "MEDIUM"   if prob >= 0.3 else "LOW")

            if pred == 1:
                st.markdown(f"""
                <div class="fraud-alert">
                ⚠️ FRAUD DETECTED — Probability: {prob:.2%}<br>
                Action: {"BLOCK TRANSACTION" if prob >= 0.8 else "HOLD FOR REVIEW"}
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="legit-alert">
                ✅ TRANSACTION APPROVED — Fraud probability: {prob:.2%}<br>
                Action: APPROVE — Transaction appears legitimate
                </div>""", unsafe_allow_html=True)

            # Probability gauge
            set_dark_style()
            fig, ax = plt.subplots(figsize=(6, 2.5))
            bar_color = '#ff6b6b' if prob > 0.5 else '#4ecdc4'
            ax.barh(['Fraud Risk'], [prob],        color=bar_color,  height=0.4)
            ax.barh(['Fraud Risk'], [1.0 - prob], left=[prob], color='#21262d', height=0.4)
            ax.axvline(x=0.5, color='#ffd93d', linestyle='--', alpha=0.6, linewidth=1.5)
            ax.set_xlim(0, 1)
            ax.set_title(f'Fraud Probability: {prob:.2%}', color='#e6edf3')
            ax.xaxis.set_major_formatter(lambda x, _: f'{x:.0%}')
            fig.patch.set_facecolor('#0d1117')
            st.pyplot(fig)
            plt.close()

            # Show which features drove the prediction
            st.markdown("**Feature values used for this prediction:**")
            st.dataframe(
                df_t.T.rename(columns={0: 'Value'}).style.format("{:.4f}"),
                use_container_width=True
            )

        except Exception as e:
            st.error(f"Prediction error: {e}")
            st.code(f"Expected columns:\n{expected_cols}", language="text")
            
# ─── Page: Model Performance ──────────────────────────────────
elif page == "📈 Model Performance":
    st.title("📈 Model Performance")
    
    # Show saved outputs if they exist
    output_files = {
        'Confusion Matrix': 'outputs/confusion_matrix.png',
        'ROC Curve': 'outputs/roc_curve.png',
        'Feature Importance': 'outputs/feature_importance.png',
        'Class Distribution': 'outputs/class_distribution.png',
        'Amount Distribution': 'outputs/amount_distribution.png',
        'Hourly Fraud Rate': 'outputs/hourly_fraud.png',
    }
    
    tabs = st.tabs(list(output_files.keys()))
    for tab, (title, path) in zip(tabs, output_files.items()):
        with tab:
            if os.path.exists(path):
                st.image(path, use_column_width=True)
            else:
                st.info(f"Run main.py to generate: {path}")
    
    st.markdown("---")
    st.subheader("Performance Benchmarks")
    
    data = {
        'Model': ['Logistic Regression', 'Random Forest', 'XGBoost'],
        'Precision': ['0.87', '0.96', '0.97'],
        'Recall': ['0.61', '0.80', '0.84'],
        'F1 Score': ['0.72', '0.87', '0.90'],
        'ROC-AUC': ['0.972', '0.979', '0.984'],
        'PR-AUC': ['0.712', '0.859', '0.887'],
    }
    st.dataframe(pd.DataFrame(data), use_container_width=True, hide_index=True)
    
    st.info("""
    **Why PR-AUC matters more than ROC-AUC for fraud detection:**
    
    With 0.17% fraud rate (extremely imbalanced), ROC-AUC can look great even for a bad model.
    PR-AUC (Precision-Recall) is more honest — it measures whether the model actually
    finds fraud cases (recall) without flagging too many legitimate ones (precision).
    """)