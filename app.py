from __future__ import annotations

import math
from pathlib import Path

import joblib
from flask import Flask, jsonify, render_template, request


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "spam_classifier.pkl"
VECTORIZER_PATH = BASE_DIR / "tfidf_vectorizer.pkl"
MAX_UPLOAD_BYTES = 2 * 1024 * 1024


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES


def load_artifacts() -> tuple[object, object]:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing model file: {MODEL_PATH}")
    if not VECTORIZER_PATH.exists():
        raise FileNotFoundError(f"Missing vectorizer file: {VECTORIZER_PATH}")

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer


MODEL, VECTORIZER = load_artifacts()


def read_uploaded_text(file_storage) -> str:
    raw_bytes = file_storage.read()
    if not raw_bytes:
        return ""
    for encoding in ("utf-8", "latin-1"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="ignore")


def predict_spam(text: str) -> dict[str, object]:
    normalized_text = (text or "").strip()
    if not normalized_text:
        raise ValueError("Please provide email content or upload a text file.")

    features = VECTORIZER.transform([normalized_text])
    prediction = int(MODEL.predict(features)[0])

    raw_score = MODEL.decision_function(features)
    if hasattr(raw_score, "item"):
        raw_score = float(raw_score.item())
    else:
        raw_score = float(raw_score[0])

    confidence = 1.0 / (1.0 + math.exp(-raw_score))
    label = "Spam" if prediction == 1 else "Not Spam"

    return {
        "prediction": prediction,
        "label": label,
        "confidence": round(confidence * 100, 2),
        "score": round(raw_score, 4),
    }


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def health():
    return jsonify({"status": "ok"})


@app.post("/api/predict")
def api_predict():
    email_text = ""

    uploaded_file = request.files.get("email_file")
    if uploaded_file and uploaded_file.filename:
        email_text = read_uploaded_text(uploaded_file)

    if not email_text:
        payload = request.get_json(silent=True) or {}
        email_text = payload.get("text", "") if isinstance(payload, dict) else ""

    if not email_text:
        email_text = request.form.get("text", "")

    try:
        result = predict_spam(email_text)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    return jsonify(result)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)