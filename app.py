"""
app.py  —  Flask API server
Deployed on Render.
Receives 6 bearing features → returns fault prediction + confidence.
Also handles LINE bot webhook for real-time alerts.
"""

import os
import json
import joblib
import numpy as np
from flask import Flask, request, jsonify
import requests

app = Flask(__name__)

# ── Load model once when server starts ────────────────────
bundle  = joblib.load("model.pkl")
MODEL   = bundle["model"]
CLASSES = bundle["classes"]

# ── LINE bot credentials (set these in Render environment) ─
LINE_TOKEN   = os.environ.get("LINE_CHANNEL_ACCESS_TOKEN", "")
LINE_SECRET  = os.environ.get("LINE_CHANNEL_SECRET", "")

# ── Fault descriptions for the LINE alert message ──────────
FAULT_INFO = {
    "Normal":    ("✅ Normal",     "Bearing is healthy. No action needed."),
    "InnerRace": ("⚠️ Inner Race", "Inner race fault detected! Check bearing lubrication."),
    "Ball":      ("⚠️ Ball Fault", "Ball fault detected! Inspect rolling elements."),
    "OuterRace": ("🚨 Outer Race", "Outer race fault detected! Schedule maintenance soon."),
}

# ─────────────────────────────────────────────────────────
# 1. Health check — just to confirm server is running
# ─────────────────────────────────────────────────────────
@app.route("/", methods=["GET"])
def home():
    return jsonify({"status": "Bearing Fault API is running ✓"})


# ─────────────────────────────────────────────────────────
# 2. Predict endpoint
#    POST /predict
#    Body (JSON):
#    {
#      "envelope_energy": 0.19,
#      "kurtosis": 5.5,
#      "ball_3rd": 0.12,
#      "inner_160hz": 1.0,
#      "outer_107hz": 0.03,
#      "rot_30hz": 0.10
#    }
# ─────────────────────────────────────────────────────────
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        # Validate all 6 features are present
        required = ["envelope_energy","kurtosis","ball_3rd",
                    "inner_160hz","outer_107hz","rot_30hz"]
        missing = [f for f in required if f not in data]
        if missing:
            return jsonify({"error": f"Missing features: {missing}"}), 400

        # Build feature vector
        features = np.array([[
            float(data["envelope_energy"]),
            float(data["kurtosis"]),
            float(data["ball_3rd"]),
            float(data["inner_160hz"]),
            float(data["outer_107hz"]),
            float(data["rot_30hz"]),
        ]])

        # Predict
        prediction = MODEL.predict(features)[0]
        probabilities = MODEL.predict_proba(features)[0]
        confidence = {cls: round(float(p) * 100, 1)
                      for cls, p in zip(CLASSES, probabilities)}

        label, description = FAULT_INFO.get(prediction, ("Unknown", "Unknown fault."))

        return jsonify({
            "prediction":  prediction,
            "label":       label,
            "description": description,
            "confidence":  confidence,
            "top_confidence": round(max(probabilities) * 100, 1),
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ─────────────────────────────────────────────────────────
# 3. LINE webhook — receives messages from LINE
#    POST /webhook
#    When user sends 6 numbers, bot predicts and replies
# ─────────────────────────────────────────────────────────
@app.route("/webhook", methods=["POST"])
def webhook():
    body = request.get_json()

    for event in body.get("events", []):
        if event.get("type") != "message":
            continue
        if event["message"].get("type") != "text":
            continue

        reply_token = event["replyToken"]
        user_text   = event["message"]["text"].strip()

        reply = handle_line_message(user_text)
        send_line_reply(reply_token, reply)

    return "OK", 200


def handle_line_message(text):
    """
    User sends 6 comma-separated numbers, e.g.:
    0.19, 5.5, 0.12, 1.0, 0.03, 0.10
    Bot replies with the fault prediction.
    """
    # Help message
    if text.lower() in ["help", "hi", "hello", "start"]:
        return (
            "🔧 Bearing Fault Diagnosis Bot\n\n"
            "Send 6 feature values separated by commas:\n"
            "envelope_energy, kurtosis, ball_3rd, inner_160hz, outer_107hz, rot_30hz\n\n"
            "Example:\n"
            "0.19, 5.5, 0.12, 1.0, 0.03, 0.10\n\n"
            "I will tell you the bearing fault state!"
        )

    # Try to parse 6 numbers
    try:
        parts = [float(x.strip()) for x in text.replace("，", ",").split(",")]
        if len(parts) != 6:
            return (
                f"❌ I received {len(parts)} values but need exactly 6.\n\n"
                "Format: e_energy, kurtosis, ball_3rd, inner_160hz, outer_107hz, rot_30hz\n"
                "Example: 0.19, 5.5, 0.12, 1.0, 0.03, 0.10"
            )

        features = np.array([parts])
        prediction   = MODEL.predict(features)[0]
        probabilities = MODEL.predict_proba(features)[0]
        top_conf     = round(max(probabilities) * 100, 1)
        label, desc  = FAULT_INFO.get(prediction, ("Unknown", ""))

        conf_lines = "\n".join(
            f"  {cls}: {round(p*100,1)}%"
            for cls, p in sorted(zip(CLASSES, probabilities),
                                  key=lambda x: -x[1])
        )

        return (
            f"{label}\n"
            f"Confidence: {top_conf}%\n\n"
            f"{desc}\n\n"
            f"All scores:\n{conf_lines}"
        )

    except ValueError:
        return (
            "❌ Could not read the numbers. Please send 6 values separated by commas.\n\n"
            "Example: 0.19, 5.5, 0.12, 1.0, 0.03, 0.10\n\n"
            "Type 'help' for instructions."
        )


def send_line_reply(reply_token, message):
    """Send a reply back to LINE."""
    if not LINE_TOKEN:
        print("No LINE token set — skipping reply.")
        return

    requests.post(
        "https://api.line.me/v2/bot/message/reply",
        headers={
            "Authorization": f"Bearer {LINE_TOKEN}",
            "Content-Type":  "application/json",
        },
        json={
            "replyToken": reply_token,
            "messages":   [{"type": "text", "text": message}],
        },
    )


# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
