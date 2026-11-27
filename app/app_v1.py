# -*- coding: utf-8 -*-

import pickle
import streamlit as st
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(
    page_title="Waste Reviews Tunisia 2025-2026",
    page_icon="♻️",
    layout="centered"
)

st.markdown("""
<style>
    /* Global */
    .stApp { background-color: #ffffff; }
            
             /* Hide Streamlit menu & footer */
    #MainMenu { visibility: hidden; }
    footer    { visibility: hidden; }
    header    { visibility: hidden; }
    
    /* Header banner */
    .header {
        background: linear-gradient(135deg, #e0f2fe, #bae6fd);
        border-radius: 16px;
        padding: 2rem 2.5rem;
        text-align: center;
        margin-bottom: 2rem;
        border: 1px solid #bae6fd;
    }
    .header h1 { color: #0369a1; font-size: 2rem; margin: 0; }
    .header p  { color: #0284c7; margin: 0.4rem 0 0; font-size: 0.95rem; }

    /* Text area */
    .stTextArea textarea {
        border-radius: 12px !important;
        border: 1.5px solid #e2e8f0 !important;
        background: #f8fafc !important;
        font-size: 1rem !important;
        padding: 12px !important;
    }
    .stTextArea textarea:focus {
        border-color: #0ea5e9 !important;
        box-shadow: 0 0 0 3px rgba(14,165,233,0.15) !important;
    }

    /* Button */
    .stButton > button {
        width: 100%;
        background: #0ea5e9;
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.7rem 1rem;
        font-size: 1rem;
        font-weight: 600;
        transition: background 0.2s;
    }
    .stButton > button:hover { background: #0284c7; color: white; }

    /* Result cards */
    .result-box {
        border-radius: 14px;
        padding: 1.2rem 1.6rem;
        margin-top: 1.5rem;
        display: flex;
        align-items: center;
        gap: 1rem;
        font-size: 1.05rem;
    }
    .result-positive { background: #f0fdf4; border: 1.5px solid #86efac; color: #166534; }
    .result-negative { background: #fff1f2; border: 1.5px solid #fca5a5; color: #991b1b; }
    .result-neutral  { background: #fefce8; border: 1.5px solid #fde047; color: #854d0e; }
    .result-emoji    { font-size: 2.2rem; }
    .result-label    { font-size: 1.4rem; font-weight: 700; }
    .result-conf     { font-size: 0.9rem; opacity: 0.75; margin-top: 2px; }

    /* Section title */
    .section-title {
        font-size: 0.85rem;
        font-weight: 600;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin: 1.5rem 0 0.5rem;
    }

    /* Footer */
    .footer {
        text-align: center;
        color: #cbd5e1;
        font-size: 0.78rem;
        margin-top: 3rem;
        padding-top: 1rem;
        border-top: 1px solid #f1f5f9;
    }
</style>
""", unsafe_allow_html=True)
 
# ── Load models ────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    vectorizer = pickle.load(open(os.path.join(BASE_DIR, "vectorizer_lr.pickle"), "rb"))
    model      = pickle.load(open(os.path.join(BASE_DIR, "model_lr.pickle"),      "rb"))
    le_label   = pickle.load(open(os.path.join(BASE_DIR, "le_label_lr.pickle"),   "rb"))
    return vectorizer, model, le_label
 
vectorizer, model, le_label = load_models()
 
# ── Header ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class="header">
    <h1>♻️ Waste Reviews Tunisia</h1>
    <p>Analyse descriptive & prédictive des avis · Tunisie</p>
</div>
""", unsafe_allow_html=True)
 
# ── Input ──────────────────────────────────────────────────────────────────
text = st.text_area("Votre texte", placeholder="Entrez le texte à analyser...", height=150, label_visibility="collapsed")
 
predict_btn = st.button("🔍 Analyser")
 
# ── Result ─────────────────────────────────────────────────────────────────
if predict_btn:
    if not text.strip():
        st.warning("⚠️ Veuillez entrer un texte avant d'analyser.")
    else:
        X          = vectorizer.transform([text])
        prediction = model.predict(X)
        proba      = model.predict_proba(X)[0]
        confidence = proba.max() * 100
        sentiment  = le_label.inverse_transform(prediction)[0]
 
        emoji_map = {"positive": "😊", "negative": "😞", "neutral": "😐"}
        label_map = {"positive": "Positif", "negative": "Négatif", "neutral": "Neutre"}
        emoji = emoji_map.get(sentiment, "🔍")
        label = label_map.get(sentiment, sentiment)
 
        st.markdown(f"""
        <div class="result-box result-{sentiment}">
            <div class="result-emoji">{emoji}</div>
            <div>
                <div class="result-label">{label}</div>
                <div class="result-conf">Confiance : {confidence:.1f} %</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
 
       
 
st.markdown('<div class="footer">Logistic Regression + TF-IDF · Projet Ingénierie des Données</div>', unsafe_allow_html=True)