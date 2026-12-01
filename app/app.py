"""
app.py
------
Flask web application for the Fake Review Detector.

Run:
    python app/app.py
Then open http://127.0.0.1:5000
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from flask import Flask, render_template, request, jsonify
from src.pipeline import load_model, predict_one

app = Flask(__name__)

# Load model once at startup
try:
    _model = load_model("model.pkl")
    _model_loaded = True
except FileNotFoundError:
    _model = None
    _model_loaded = False


@app.route("/")
def index():
    return render_template("index.html", model_ready=_model_loaded)


@app.route("/predict", methods=["POST"])
def predict():
    if not _model_loaded:
        return jsonify({"error": "Model not trained yet. Run train.py first."}), 503

    data = request.get_json(silent=True) or {}
    review_text = (data.get("review_text") or "").strip()
    rating = data.get("rating")  # optional float 1–5

    if not review_text:
        return jsonify({"error": "review_text is required"}), 400
    if len(review_text) < 10:
        return jsonify({"error": "Review is too short to classify reliably."}), 400

    try:
        rating_val = float(rating) if rating is not None else None
    except (TypeError, ValueError):
        rating_val = None

    result = predict_one(_model, review_text, rating=rating_val)
    return jsonify(result)


@app.route("/predict_batch", methods=["POST"])
def predict_batch():
    """
    Batch prediction endpoint.
    Accepts JSON: {"reviews": ["review1", "review2", ...]}
    Returns:    {"results": [{label, confidence, ...}, ...]}
    """
    if not _model_loaded:
        return jsonify({"error": "Model not trained yet. Run train.py first."}), 503

    data = request.get_json(silent=True) or {}
    reviews = data.get("reviews") or []

    if not reviews or not isinstance(reviews, list):
        return jsonify({"error": "reviews must be a non-empty list of strings"}), 400
    if len(reviews) > 50:
        return jsonify({"error": "Maximum 50 reviews per batch request"}), 400

    results = []
    for item in reviews:
        text = str(item).strip()
        if len(text) < 10:
            results.append({"error": "Too short to classify", "review": text[:80]})
        else:
            r = predict_one(_model, text)
            r["review_snippet"] = text[:100] + ("..." if len(text) > 100 else "")
            results.append(r)

    return jsonify({"results": results})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
