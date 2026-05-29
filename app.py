import os
from dotenv import load_dotenv
load_dotenv()
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tempfile
import os
from PIL import Image
from emotion_engine import analyze_face, analyze_text, multimodal_fusion, bias_audit

st.set_page_config(page_title="EmotionLens", page_icon="🎭", layout="wide")

st.markdown("""
<style>
  .main { background-color: #0f1117; }
  .metric-card { background:#1a1d27; border:1px solid #2a2d3a; border-radius:10px; padding:1rem 1.25rem; margin-bottom:0.5rem; }
  .metric-label { font-size:11px; color:#888; text-transform:uppercase; letter-spacing:0.05em; }
  .metric-value { font-size:26px; font-weight:600; color:#eee; }
  .emotion-bar { height:8px; border-radius:4px; margin:4px 0; }
  .bias-flag { background:#3a1a1a; border-left:4px solid #e05c2a; border-radius:0 8px 8px 0; padding:0.75rem 1rem; margin:0.5rem 0; font-size:13px; color:#e05c2a; }
  .bias-ok { background:#1a2a1a; border-left:4px solid #1d9e75; border-radius:0 8px 8px 0; padding:0.75rem 1rem; margin:0.5rem 0; font-size:13px; color:#1d9e75; }
  h1,h2,h3 { color:#eee !important; }
</style>
""", unsafe_allow_html=True)

# ── Emotion colors ─────────────────────────────────────────────
EMOTION_COLORS = {
    "happy":     "#f0c040",
    "sad":       "#3b8bd4",
    "angry":     "#e05c2a",
    "fearful":   "#7f77dd",
    "disgusted": "#1d9e75",
    "surprised": "#e07a50",
    "neutral":   "#888888"
}

EMOTION_ICONS = {
    "happy":"😊", "sad":"😢", "angry":"😠",
    "fearful":"😨", "disgusted":"🤢",
    "surprised":"😲", "neutral":"😐"
}

def emotion_bar_chart(emotions: dict, title: str):
    fig, ax = plt.subplots(figsize=(6, 3))
    fig.patch.set_facecolor("#0f1117")
    ax.set_facecolor("#0f1117")

    emotions_sorted = dict(sorted(emotions.items(), key=lambda x: x[1], reverse=True))
    colors = [EMOTION_COLORS.get(e, "#888") for e in emotions_sorted.keys()]

    bars = ax.barh(list(emotions_sorted.keys()), list(emotions_sorted.values()),
                   color=colors, edgecolor="#222", linewidth=0.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Score", color="#888", fontsize=10)
    ax.set_title(title, color="#eee", fontsize=12, pad=10)
    ax.tick_params(colors="#888")
    ax.spines[:].set_color("#333")
    ax.bar_label(bars, fmt="%.1f", color="#888", fontsize=9, padding=3)
    plt.tight_layout()
    return fig

# ── Session state ──────────────────────────────────────────────
if "analysis_history" not in st.session_state:
    st.session_state.analysis_history = []

# ── Header ─────────────────────────────────────────────────────
st.title("🎭 EmotionLens")
st.markdown("*Multimodal emotion AI — fuses facial expressions + text analysis with bias auditing*")
st.divider()

tab1, tab2, tab3 = st.tabs(["🔍 Analyze", "📊 Bias Audit", "📚 About"])

# ════════════════════════════════════════════════════
# Tab 1 — Analyze
# ════════════════════════════════════════════════════
with tab1:
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📸 Facial Expression Analysis")
        uploaded = st.file_uploader("Upload a face image", type=["jpg","jpeg","png"])
        face_result = None

        if uploaded:
            img = Image.open(uploaded)
            st.image(img, caption="Uploaded image", width=250)

            with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as f:
                img.save(f.name)
                tmp_path = f.name

            with st.spinner("Analyzing facial expression..."):
                face_result = analyze_face(tmp_path)
            os.unlink(tmp_path)

            if face_result["success"]:
                dom = face_result["dominant_emotion"]
                icon = EMOTION_ICONS.get(dom, "🎭")
                st.success(f"Dominant emotion: {icon} **{dom.upper()}**")

                col_a, col_b, col_c = st.columns(3)
                with col_a:
                    st.markdown(f'<div class="metric-card"><div class="metric-label">Age</div><div class="metric-value">{face_result["age"]}</div></div>', unsafe_allow_html=True)
                with col_b:
                    st.markdown(f'<div class="metric-card"><div class="metric-label">Gender</div><div class="metric-value">{face_result["gender"]}</div></div>', unsafe_allow_html=True)
                with col_c:
                    st.markdown(f'<div class="metric-card"><div class="metric-label">Ethnicity</div><div class="metric-value" style="font-size:14px;">{face_result["race"]}</div></div>', unsafe_allow_html=True)

                fig = emotion_bar_chart(face_result["emotions"], "Facial Emotion Scores")
                st.pyplot(fig)
                plt.close()
            else:
                st.error(f"Face analysis failed: {face_result.get('error')}")

    with col2:
        st.subheader("💬 Text Emotion Analysis")
        text_input = st.text_area(
            "Enter text to analyze:",
            placeholder="Type anything — a message, review, caption...",
            height=120
        )
        text_result = None

        if st.button("Analyze Text", type="primary") and text_input.strip():
            with st.spinner("Analyzing text emotion..."):
                text_result = analyze_text(text_input)

            dom  = text_result["dominant_emotion"]
            icon = EMOTION_ICONS.get(dom, "🎭")
            st.success(f"Dominant emotion: {icon} **{dom.upper()}**")

            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown(f'<div class="metric-card"><div class="metric-label">Sentiment</div><div class="metric-value" style="font-size:16px;">{text_result["sentiment"]}</div></div>', unsafe_allow_html=True)
            with col_b:
                st.markdown(f'<div class="metric-card"><div class="metric-label">Intensity</div><div class="metric-value" style="font-size:16px;">{text_result["intensity"]}</div></div>', unsafe_allow_html=True)

            st.markdown(f"*{text_result['explanation']}*")
            fig = emotion_bar_chart(text_result["emotions"], "Text Emotion Scores")
            st.pyplot(fig)
            plt.close()

    # Multimodal fusion
    if face_result and face_result.get("success") and text_result:
        st.divider()
        st.subheader("🔀 Multimodal Fusion Result")

        fusion = multimodal_fusion(face_result, text_result)
        dom    = fusion["dominant_emotion"]
        icon   = EMOTION_ICONS.get(dom, "🎭")

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f'<div class="metric-card"><div class="metric-label">Fused Emotion</div><div class="metric-value">{icon} {dom}</div></div>', unsafe_allow_html=True)
        with col2:
            st.markdown(f'<div class="metric-card"><div class="metric-label">Confidence</div><div class="metric-value">{fusion["confidence"]}%</div></div>', unsafe_allow_html=True)
        with col3:
            st.markdown(f'<div class="metric-card"><div class="metric-label">Face says</div><div class="metric-value" style="font-size:16px;">{EMOTION_ICONS.get(fusion["face_dominant"],"")} {fusion["face_dominant"]}</div></div>', unsafe_allow_html=True)
        with col4:
            agree_color = "#1d9e75" if fusion["agreement_score"] > 70 else "#f0c040"
            st.markdown(f'<div class="metric-card"><div class="metric-label">Agreement</div><div class="metric-value" style="color:{agree_color};">{fusion["agreement_score"]}%</div></div>', unsafe_allow_html=True)

        fig = emotion_bar_chart(fusion["fused_scores"], "Fused Emotion Scores (60% face + 40% text)")
        st.pyplot(fig)
        plt.close()

        # Save to history for bias audit
        st.session_state.analysis_history.append({
            "face_success": True,
            "gender":       face_result.get("gender"),
            "race":         face_result.get("race"),
            "confidence":   fusion["confidence"],
            "dominant":     dom,
            "text":         text_input[:50]
        })

    elif text_result and not face_result:
        # Text only
        st.session_state.analysis_history.append({
            "face_success": False,
            "dominant":     text_result["dominant_emotion"],
            "text":         text_input[:50]
        })

# ════════════════════════════════════════════════════
# Tab 2 — Bias Audit
# ════════════════════════════════════════════════════
with tab2:
    st.subheader("⚖️ Bias Audit Dashboard")
    st.markdown("Analyzes whether the model performs differently across demographic groups.")

    history = st.session_state.analysis_history
    audit   = bias_audit(history)

    if not audit or audit.get("samples_analyzed", 0) == 0:
        st.info("No multimodal analyses yet. Upload face images + text in the Analyze tab to populate the bias audit.")

        # Show example bias audit with dummy data
        st.markdown("### Example bias audit (demo data)")
        demo_audit = {
            "gender_confidence": {"Man": 78.2, "Woman": 71.4},
            "race_confidence":   {"white": 80.1, "asian": 75.3, "black": 68.9, "latino hispanic": 72.1},
            "bias_flags":        ["Racial bias detected: confidence varies by 11.2 points across groups"],
            "samples_analyzed":  12
        }
        _audit = demo_audit
    else:
        _audit = audit

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Confidence by gender**")
        if _audit.get("gender_confidence"):
            for gender, score in _audit["gender_confidence"].items():
                color = "#1d9e75" if score > 70 else "#f0c040"
                st.markdown(f"{gender}: **{score}%**")
                st.progress(score/100)

    with col2:
        st.markdown("**Confidence by ethnicity**")
        if _audit.get("race_confidence"):
            for race, score in _audit["race_confidence"].items():
                color = "#1d9e75" if score > 70 else "#f0c040"
                st.markdown(f"{race}: **{score}%**")
                st.progress(score/100)

    st.markdown("### Bias flags")
    if _audit.get("bias_flags"):
        for flag in _audit["bias_flags"]:
            st.markdown(f'<div class="bias-flag">⚠️ {flag}</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="bias-ok">✅ No significant bias detected across demographic groups</div>', unsafe_allow_html=True)

    st.markdown(f"*Samples analyzed: {_audit.get('samples_analyzed', 0)}*")

# ════════════════════════════════════════════════════
# Tab 3 — About
# ════════════════════════════════════════════════════
with tab3:
    st.subheader("How EmotionLens works")
    st.markdown("""
    **Multimodal emotion analysis** combines two independent signals:

    **1. Facial Expression Analysis (60% weight)**
    Uses DeepFace with the FER+ model to detect emotions from facial geometry.
    Also extracts age, gender, and ethnicity for bias auditing.

    **2. Text Emotion Analysis (40% weight)**
    Uses LLaMA 3.3 70B via Groq API to analyze emotional content in text.
    Detects sentiment, intensity, and emotion scores across 7 categories.

    **3. Multimodal Fusion**
    Weighted average of both signals. Agreement score shows how aligned
    the face and text signals are — low agreement may indicate mixed emotions
    or deceptive expression.

    **4. Bias Audit Layer**
    Tracks model confidence across demographic groups. Flags when any group
    shows >15 point confidence gap — a signal of potential bias in the model.

    **Emotion categories:** happy · sad · angry · fearful · disgusted · surprised · neutral
    """)