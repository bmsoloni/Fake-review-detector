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

# Allow imports from project root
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


def _predict(text: str) -> dict:
    """Run the pipeline and return label + confidence."""
    return predict_one(_model, text)


@app.route("/")
def index():
    return render_template("index.html", model_ready=_model_loaded)


@app.route("/predict", methods=["POST"])
def predict():
    if not _model_loaded:
        return jsonify({"error": "Model not trained yet. Run train.py first."}), 503

    data = request.get_json(silent=True) or {}
    review_text = (data.get("review_text") or "").strip()

    if not review_text:
        return jsonify({"error": "review_text is required"}), 400
    if len(review_text) < 10:
        return jsonify({"error": "Review is too short to classify reliably."}), 400

    result = _predict(review_text)
    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
