# 🎭 EmotionLens — Multimodal Emotion AI with Bias Auditing

Fuses facial expression analysis and text sentiment to detect emotions, with a bias audit layer that flags demographic performance gaps.

## What it does
- **Facial analysis** — DeepFace (FER+ model) detects emotions from uploaded images
- **Text analysis** — LLaMA 3.3 70B analyzes emotional tone in text
- **Multimodal fusion** — weighted combination (60% face + 40% text) with agreement score
- **Bias audit** — tracks model confidence across gender and ethnicity groups, flags >15 point gaps

## Why bias auditing matters
DeepFace achieves ~65-70% accuracy on real-world images. The bias audit layer exists to systematically detect when the model performs worse on specific demographic groups — a critical but often ignored problem in emotion AI.

## Tech stack
`Python` `DeepFace` `TensorFlow` `Groq API` `LLaMA 3.3 70B` `Streamlit` `OpenCV`

## Run locally
```bash
pip install -r requirements.txt
# Add GROQ_API_KEY to config.py
streamlit run app.py
```