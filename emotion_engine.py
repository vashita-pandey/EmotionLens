import os
from dotenv import load_dotenv
load_dotenv()
import os
import json
import numpy as np
from groq import Groq
from deepface import DeepFace
import cv2
from PIL import Image
import tempfile

groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

# ── 1. Analyze facial emotion from image ──────────────────────
def analyze_face(image_path: str) -> dict:
    try:
        result = DeepFace.analyze(
            img_path=image_path,
            actions=["emotion", "age", "gender", "race"],
            enforce_detection=False,
            silent=True
        )
        if isinstance(result, list):
            result = result[0]

        return {
            "success":        True,
            "dominant_emotion": result["dominant_emotion"],
            "emotions":         result["emotion"],
            "age":              result["age"],
            "gender":           result["dominant_gender"],
            "race":             result["dominant_race"],
            "race_scores":      result["race"],
        }
    except Exception as e:
        return {"success": False, "error": str(e)}

# ── 2. Analyze text emotion using LLM ─────────────────────────
def analyze_text(text: str) -> dict:
    prompt = f"""Analyze the emotional content of this text and return a JSON object.

Text: "{text}"

Return ONLY this JSON:
{{
  "dominant_emotion": "happy/sad/angry/fearful/disgusted/surprised/neutral",
  "emotions": {{
    "happy": 0-100,
    "sad": 0-100,
    "angry": 0-100,
    "fearful": 0-100,
    "disgusted": 0-100,
    "surprised": 0-100,
    "neutral": 0-100
  }},
  "sentiment": "positive/negative/neutral",
  "intensity": "low/medium/high",
  "explanation": "one sentence explaining the emotional tone"
}}"""

    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2
    )
    raw = response.choices[0].message.content.strip()
    if "```" in raw:
        raw = raw.split("```")[1]
        if raw.startswith("json"): raw = raw[4:]
    try:
        return json.loads(raw)
    except:
        return {
            "dominant_emotion": "neutral",
            "emotions": {"happy":0,"sad":0,"angry":0,"fearful":0,
                        "disgusted":0,"surprised":0,"neutral":100},
            "sentiment": "neutral",
            "intensity": "low",
            "explanation": "Could not parse response"
        }

# ── 3. Combine face + text into multimodal score ───────────────
def multimodal_fusion(face_result: dict, text_result: dict,
                      face_weight=0.6, text_weight=0.4) -> dict:
    emotions = ["happy","sad","angry","fearful","disgusted","surprised","neutral"]

    face_emotions = {e: face_result.get("emotions", {}).get(e, 0) for e in emotions}
    text_emotions = {e: text_result.get("emotions", {}).get(e, 0) for e in emotions}

    # Normalize
    face_total = sum(face_emotions.values()) or 1
    text_total = sum(text_emotions.values()) or 1
    face_norm  = {e: v/face_total*100 for e, v in face_emotions.items()}
    text_norm  = {e: v/text_total*100 for e, v in text_emotions.items()}

    # Weighted fusion
    fused = {e: face_norm[e]*face_weight + text_norm[e]*text_weight
             for e in emotions}

    dominant = max(fused, key=fused.get)

    # Agreement score — how much face and text agree
    agreement = 100 - np.mean([abs(face_norm[e] - text_norm[e]) for e in emotions])

    return {
        "dominant_emotion": dominant,
        "fused_scores":     {e: round(v, 1) for e, v in fused.items()},
        "face_dominant":    face_result.get("dominant_emotion", "unknown"),
        "text_dominant":    text_result.get("dominant_emotion", "unknown"),
        "agreement_score":  round(float(agreement), 1),
        "confidence":       round(fused[dominant], 1)
    }

# ── 4. Bias audit ──────────────────────────────────────────────
def bias_audit(results: list) -> dict:
    if not results:
        return {}

    from collections import defaultdict
    by_gender = defaultdict(list)
    by_race   = defaultdict(list)

    for r in results:
        if r.get("face_success"):
            gender = r.get("gender", "unknown")
            race   = r.get("race", "unknown")
            conf   = r.get("confidence", 50)
            by_gender[gender].append(conf)
            by_race[race].append(conf)

    gender_avg = {g: round(np.mean(scores), 1)
                  for g, scores in by_gender.items() if scores}
    race_avg   = {r: round(np.mean(scores), 1)
                  for r, scores in by_race.items() if scores}

    # Flag if any group differs by more than 15 points
    flags = []
    if gender_avg:
        g_vals = list(gender_avg.values())
        if max(g_vals) - min(g_vals) > 15:
            flags.append(f"Gender bias detected: confidence varies by "
                        f"{max(g_vals)-min(g_vals):.0f} points across groups")

    if race_avg:
        r_vals = list(race_avg.values())
        if max(r_vals) - min(r_vals) > 15:
            flags.append(f"Racial bias detected: confidence varies by "
                        f"{max(r_vals)-min(r_vals):.0f} points across groups")

    return {
        "gender_confidence": gender_avg,
        "race_confidence":   race_avg,
        "bias_flags":        flags,
        "samples_analyzed":  len(results)
    }

# ── Quick test ─────────────────────────────────────────────────
if __name__ == "__main__":
    print("Testing text analysis...")
    text_result = analyze_text("I am so excited and happy about this amazing opportunity!")
    print(f"Text dominant emotion: {text_result['dominant_emotion']}")
    print(f"Explanation: {text_result['explanation']}")
    print("\n✓ Engine ready")