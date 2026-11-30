"""
pipeline.py
-----------
Builds the feature extraction + classification pipeline.

Two transformer modes:
  - 'tfidf'  (default, fast, no GPU needed)
  - 'bert'   (Phase 3: sentence-transformers all-MiniLM-L6-v2, much more accurate)

Two classifiers:
  - 'random_forest'
  - 'xgboost'
"""

import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.sparse import hstack, csr_matrix, issparse

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix
from xgboost import XGBClassifier

from src.preprocess import clean_text, extract_features, get_feature_names

MODELS_DIR = Path(__file__).parent.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# TF-IDF + hand-crafted feature transformer (Phase 1 & 2)
# ---------------------------------------------------------------------------

class TfidfFeatureTransformer(BaseEstimator, TransformerMixin):
    """
    Combines:
      - TF-IDF on cleaned text (sparse, unigrams + bigrams)
      - 20 hand-crafted stylometric + linguistic features (Phase 2)
    into a single sparse feature matrix.
    """

    def __init__(self, max_features: int = 5000):
        self.max_features = max_features
        self.tfidf = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2))

    def _get_texts(self, X):
        if isinstance(X, pd.DataFrame):
            return X["review_text"].apply(clean_text).values
        return np.array([clean_text(t) for t in X])

    def _get_handcraft(self, X):
        if isinstance(X, pd.DataFrame):
            raw = X["review_text"].values
        else:
            raw = np.array(X)
        rows = [list(extract_features(t).values()) for t in raw]
        return csr_matrix(np.array(rows, dtype=np.float32))

    def fit(self, X, y=None):
        texts = self._get_texts(X)
        self.tfidf.fit(texts)
        return self

    def transform(self, X):
        texts = self._get_texts(X)
        tfidf_mat = self.tfidf.transform(texts)
        hand_mat = self._get_handcraft(X)
        return hstack([tfidf_mat, hand_mat])

    def get_feature_names(self):
        tfidf_names = list(self.tfidf.get_feature_names_out())
        hand_names = get_feature_names()
        return tfidf_names + hand_names


# ---------------------------------------------------------------------------
# BERT (sentence-transformers) + hand-crafted feature transformer (Phase 3)
# ---------------------------------------------------------------------------

class BertFeatureTransformer(BaseEstimator, TransformerMixin):
    """
    Combines:
      - BERT sentence embeddings via all-MiniLM-L6-v2 (384-dim, dense)
      - 20 hand-crafted linguistic features
    into a dense float32 matrix. No GPU required.
    """

    MODEL_NAME = "all-MiniLM-L6-v2"

    def __init__(self):
        self._model = None

    def _load_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError:
                raise ImportError(
                    "sentence-transformers is not installed.\n"
                    "Run: pip install sentence-transformers"
                )
            print(f"Loading BERT model: {self.MODEL_NAME} ...")
            self._model = SentenceTransformer(self.MODEL_NAME)
            print("BERT model loaded.")
        return self._model

    def _get_raw_texts(self, X):
        if isinstance(X, pd.DataFrame):
            return X["review_text"].tolist()
        return list(X)

    def _get_handcraft(self, X):
        texts = self._get_raw_texts(X)
        rows = [list(extract_features(t).values()) for t in texts]
        return np.array(rows, dtype=np.float32)

    def fit(self, X, y=None):
        self._load_model()   # warm up / download on first fit
        return self

    def transform(self, X):
        model = self._load_model()
        texts = self._get_raw_texts(X)
        embeddings = model.encode(texts, show_progress_bar=len(texts) > 100,
                                   convert_to_numpy=True, normalize_embeddings=True)
        hand_mat = self._get_handcraft(X)
        return np.hstack([embeddings, hand_mat]).astype(np.float32)

    def get_feature_names(self):
        dim = 384  # all-MiniLM-L6-v2 output dimension
        bert_names = [f"bert_{i}" for i in range(dim)]
        return bert_names + get_feature_names()


# ---------------------------------------------------------------------------
# Pipeline factory
# ---------------------------------------------------------------------------

def build_pipeline(classifier: str = "random_forest", transformer: str = "tfidf"):
    """
    Parameters
    ----------
    classifier  : 'random_forest' | 'xgboost'
    transformer : 'tfidf' (default, fast) | 'bert' (Phase 3, more accurate)

    Returns
    -------
    dict with keys 'transformer', 'clf', 'transformer_type'
    """
    if transformer == "bert":
        feat_transformer = BertFeatureTransformer()
    else:
        feat_transformer = TfidfFeatureTransformer(max_features=5000)

    if classifier == "random_forest":
        clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    elif classifier == "xgboost":
        clf = XGBClassifier(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=6,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        )
    else:
        raise ValueError(
            f"Unknown classifier '{classifier}'. Choose 'random_forest' or 'xgboost'."
        )

    return {"transformer": feat_transformer, "clf": clf, "transformer_type": transformer}


# ---------------------------------------------------------------------------
# Train / evaluate / predict / save / load
# ---------------------------------------------------------------------------

def train(model: dict, X_train: pd.DataFrame, y_train: pd.Series) -> dict:
    X_feat = model["transformer"].fit_transform(X_train, y_train)
    if issparse(X_feat):
        X_fit = X_feat
    else:
        X_fit = X_feat
    model["clf"].fit(X_fit, y_train)
    return model


def evaluate(model: dict, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    X_feat = model["transformer"].transform(X_test)
    y_pred = model["clf"].predict(X_feat)
    report = classification_report(
        y_test, y_pred, target_names=["genuine", "fake"], output_dict=True
    )
    cm = confusion_matrix(y_test, y_pred)
    print("\n=== Classification Report ===")
    print(classification_report(y_test, y_pred, target_names=["genuine", "fake"]))
    print("Confusion Matrix:")
    print(cm)
    return {"report": report, "confusion_matrix": cm}


def predict_one(model: dict, text: str) -> dict:
    """
    Predict a single review string.
    Returns label, confidence, probabilities, and explanatory signals.
    """
    from src.dataset import LABEL_INV

    df = pd.DataFrame({"review_text": [text]})
    X_feat = model["transformer"].transform(df)
    label_enc = int(model["clf"].predict(X_feat)[0])
    proba = model["clf"].predict_proba(X_feat)[0]
    confidence = round(float(proba[label_enc]) * 100, 1)

    # Compute human-readable signals for the UI
    feats = extract_features(text)
    signals = _build_signals(feats)

    return {
        "label": LABEL_INV[label_enc],
        "confidence": confidence,
        "probabilities": {
            "genuine": round(float(proba[0]) * 100, 1),
            "fake": round(float(proba[1]) * 100, 1),
        },
        "signals": signals,
    }


def _build_signals(feats: dict) -> list[dict]:
    """
    Translate raw feature values into human-readable signal cards for the UI.
    Returns a list of {label, value, type} dicts.
    type is 'fake_signal' | 'genuine_signal' | 'neutral'
    """
    signals = []

    if feats["has_contrast"]:
        signals.append({
            "label": "Contains contrast words (but/however/though)",
            "detail": "Genuine reviewers acknowledge both pros and cons",
            "type": "genuine_signal",
        })
    if feats["has_temporal"]:
        signals.append({
            "label": "Contains time references (after X weeks/days)",
            "detail": "Real buyers often mention usage over time",
            "type": "genuine_signal",
        })
    if feats["specificity_score"] > 0.05:
        signals.append({
            "label": f"Mentions specific product features ({feats['temporal_count'] + int(feats['specificity_score']*feats['word_count'])} found)",
            "detail": "Specific nouns (battery, screen, sound) signal real experience",
            "type": "genuine_signal",
        })
    if feats["first_person_ratio"] > 0.03:
        signals.append({
            "label": "Uses first-person language (I / my / we)",
            "detail": "Personal pronouns indicate a real buyer's experience",
            "type": "genuine_signal",
        })
    if feats["generic_adj_density"] > 0.15:
        signals.append({
            "label": "High density of vague superlatives (amazing/best/perfect)",
            "detail": "Fake reviews rely on generic praise without specifics",
            "type": "fake_signal",
        })
    if feats["exclamation_density"] > 0.1:
        signals.append({
            "label": f"Excessive exclamation marks ({feats['multi_exclaim']} multi-!)",
            "detail": "Overuse of '!' is a strong fake review indicator",
            "type": "fake_signal",
        })
    if feats["capital_ratio"] > 0.08:
        signals.append({
            "label": "Unusual amount of CAPITAL LETTERS",
            "detail": "Shouting text pattern is common in fake/promotional reviews",
            "type": "fake_signal",
        })
    if feats["unique_word_ratio"] < 0.6:
        signals.append({
            "label": "Low vocabulary diversity (repetitive words)",
            "detail": "Fake reviews repeat the same words to fill space",
            "type": "fake_signal",
        })
    if feats["sentiment_extremity"] > 0.8:
        signals.append({
            "label": "Extremely one-sided sentiment (no negatives at all)",
            "detail": "Real reviews almost always mention at least one imperfection",
            "type": "fake_signal",
        })
    if feats["is_too_short"]:
        signals.append({
            "label": "Very short review (fewer than 8 words)",
            "detail": "Suspiciously brief with no useful information",
            "type": "fake_signal",
        })

    return signals


def save_model(model: dict, name: str = "model.pkl") -> Path:
    path = MODELS_DIR / name
    joblib.dump(model, path)
    print(f"Model saved: {path}")
    return path


def load_model(name: str = "model.pkl") -> dict:
    path = MODELS_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"No saved model at {path}. Train first.")
    return joblib.load(path)
