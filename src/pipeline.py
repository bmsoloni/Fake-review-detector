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

Phase 5 improvements:
  - sklearn Pipeline instead of plain dict (no data leakage, cleaner serialisation)
  - class_weight='balanced' on RandomForest; scale_pos_weight on XGBoost
  - CalibratedClassifierCV for trustworthy probability estimates
  - StratifiedKFold cross-validation report at training time
  - PR-AUC reported alongside accuracy / F1
  - SHAP feature-importance values (saved to models/ and returned from evaluate)
"""

import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.sparse import hstack, csr_matrix, issparse

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.preprocess import clean_text, extract_features, get_feature_names

MODELS_DIR = Path(__file__).parent.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# TF-IDF + hand-crafted feature transformer (Phase 1, 2 & 5)
# ---------------------------------------------------------------------------

class TfidfFeatureTransformer(BaseEstimator, TransformerMixin):
    """
    Combines:
      - TF-IDF on cleaned text (sparse, unigrams + bigrams)
      - 32 hand-crafted stylometric + linguistic features (Phase 2 & 5)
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

    def get_feature_names_out(self):
        tfidf_names = list(self.tfidf.get_feature_names_out())
        hand_names = get_feature_names()
        return np.array(tfidf_names + hand_names)


# ---------------------------------------------------------------------------
# BERT (sentence-transformers) + hand-crafted feature transformer (Phase 3)
# ---------------------------------------------------------------------------

class BertFeatureTransformer(BaseEstimator, TransformerMixin):
    """
    Combines:
      - BERT sentence embeddings via all-MiniLM-L6-v2 (384-dim, dense)
      - 32 hand-crafted linguistic features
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
        self._load_model()
        return self

    def transform(self, X):
        model = self._load_model()
        texts = self._get_raw_texts(X)
        embeddings = model.encode(
            texts,
            show_progress_bar=len(texts) > 100,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        hand_mat = self._get_handcraft(X)
        return np.hstack([embeddings, hand_mat]).astype(np.float32)

    def get_feature_names_out(self):
        dim = 384  # all-MiniLM-L6-v2 output dimension
        bert_names = [f"bert_{i}" for i in range(dim)]
        return np.array(bert_names + get_feature_names())


# ---------------------------------------------------------------------------
# Pipeline factory
# ---------------------------------------------------------------------------

def build_pipeline(
    classifier: str = "random_forest",
    transformer: str = "tfidf",
    calibrate: bool = True,
) -> Pipeline:
    """
    Parameters
    ----------
    classifier  : 'random_forest' | 'xgboost'
    transformer : 'tfidf' (default, fast) | 'bert' (Phase 3, more accurate)
    calibrate   : wrap classifier in CalibratedClassifierCV for reliable probabilities

    Returns
    -------
    sklearn Pipeline with steps: [('features', transformer), ('clf', classifier)]
    """
    if transformer == "bert":
        feat_transformer = BertFeatureTransformer()
    else:
        feat_transformer = TfidfFeatureTransformer(max_features=5000)

    if classifier == "random_forest":
        base_clf = RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",   # handles class imbalance
            random_state=42,
            n_jobs=-1,
        )
    elif classifier == "xgboost":
        base_clf = XGBClassifier(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=6,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
            # scale_pos_weight is set after data loading when we know the ratio
        )
    else:
        raise ValueError(
            f"Unknown classifier '{classifier}'. Choose 'random_forest' or 'xgboost'."
        )

    if calibrate:
        clf = CalibratedClassifierCV(base_clf, cv=3, method="isotonic")
    else:
        clf = base_clf

    return Pipeline(
        steps=[
            ("features", feat_transformer),
            ("clf", clf),
        ]
    )


# ---------------------------------------------------------------------------
# Train / cross-validate / evaluate / predict / save / load
# ---------------------------------------------------------------------------

def train(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    run_cv: bool = True,
    n_cv_folds: int = 5,
) -> Pipeline:
    """
    Fit the pipeline on training data.
    Optionally runs StratifiedKFold cross-validation and prints CV scores.
    """
    if run_cv:
        print(f"\nRunning {n_cv_folds}-fold stratified cross-validation ...")
        cv = StratifiedKFold(n_splits=n_cv_folds, shuffle=True, random_state=42)
        cv_results = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=["f1_weighted", "roc_auc", "average_precision"],
            n_jobs=1,   # pipeline already uses n_jobs=-1 internally
            return_train_score=False,
        )
        print(f"  CV F1 (weighted) : {cv_results['test_f1_weighted'].mean():.4f} "
              f"± {cv_results['test_f1_weighted'].std():.4f}")
        print(f"  CV ROC-AUC       : {cv_results['test_roc_auc'].mean():.4f} "
              f"± {cv_results['test_roc_auc'].std():.4f}")
        print(f"  CV PR-AUC        : {cv_results['test_average_precision'].mean():.4f} "
              f"± {cv_results['test_average_precision'].std():.4f}")

    print("\nFitting final model on full training set ...")
    pipeline.fit(X_train, y_train)
    return pipeline


def evaluate(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    save_shap: bool = True,
) -> dict:
    """
    Evaluate on the test set.
    Prints classification report, confusion matrix, and PR-AUC.
    Optionally computes and saves SHAP values.
    """
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    report = classification_report(
        y_test, y_pred, target_names=["genuine", "fake"], output_dict=True
    )
    cm = confusion_matrix(y_test, y_pred)
    pr_auc = average_precision_score(y_test, y_proba)

    print("\n=== Classification Report ===")
    print(classification_report(y_test, y_pred, target_names=["genuine", "fake"]))
    print("Confusion Matrix:")
    print(cm)
    print(f"\nPR-AUC (Precision-Recall): {pr_auc:.4f}")

    shap_result = None
    if save_shap:
        shap_result = _compute_shap(pipeline, X_test)

    return {
        "report": report,
        "confusion_matrix": cm,
        "pr_auc": pr_auc,
        "shap": shap_result,
    }


def _compute_shap(pipeline: Pipeline, X_test: pd.DataFrame) -> dict | None:
    """
    Compute SHAP feature importances for the test set.
    Works with TF-IDF mode (TreeExplainer on the inner forest/xgboost).
    Saves a summary plot to models/shap_summary.png and returns mean |SHAP| per feature.
    """
    try:
        import shap
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("SHAP/matplotlib not installed — skipping SHAP analysis.")
        return None

    transformer = pipeline.named_steps["features"]
    clf_step = pipeline.named_steps["clf"]

    # Unwrap CalibratedClassifierCV → get the underlying estimator
    if hasattr(clf_step, "calibrated_classifiers_"):
        # CalibratedClassifierCV fitted → grab first base estimator
        inner_clf = clf_step.calibrated_classifiers_[0].estimator
    elif hasattr(clf_step, "estimator"):
        inner_clf = clf_step.estimator
    else:
        inner_clf = clf_step

    # Transform test data to feature matrix
    X_feat = transformer.transform(X_test)
    if issparse(X_feat):
        X_dense = X_feat.toarray()
    else:
        X_dense = np.array(X_feat)

    try:
        feature_names = transformer.get_feature_names_out()
    except Exception:
        feature_names = [f"f{i}" for i in range(X_dense.shape[1])]

    print("\nComputing SHAP values (this may take a moment) ...")
    try:
        explainer = shap.TreeExplainer(inner_clf)
        shap_values = explainer.shap_values(X_dense)

        # For binary classification shap_values may be a list [class0, class1]
        if isinstance(shap_values, list):
            sv = shap_values[1]  # fake class
        else:
            sv = shap_values

        mean_abs_shap = np.abs(sv).mean(axis=0)
        top_n = 20
        top_idx = np.argsort(mean_abs_shap)[::-1][:top_n]
        top_features = [(feature_names[i], float(mean_abs_shap[i])) for i in top_idx]

        print(f"\nTop {top_n} features by mean |SHAP|:")
        for name, val in top_features:
            bar = "█" * int(val * 300)
            print(f"  {name:<35} {val:.4f}  {bar}")

        # Save SHAP summary plot
        plt.figure(figsize=(10, 7))
        shap.summary_plot(
            sv, X_dense,
            feature_names=feature_names,
            max_display=top_n,
            show=False,
            plot_type="bar",
        )
        plot_path = MODELS_DIR / "shap_summary.png"
        plt.tight_layout()
        plt.savefig(plot_path, dpi=120, bbox_inches="tight")
        plt.close()
        print(f"SHAP summary plot saved: {plot_path}")

        return {"top_features": top_features}

    except Exception as exc:
        print(f"SHAP computation failed: {exc}")
        return None


def predict_one(pipeline: Pipeline, text: str, rating: float = None) -> dict:
    """
    Predict a single review string.
    Returns label, confidence, probabilities, signals, and confidence_tier.

    Parameters
    ----------
    pipeline : fitted sklearn Pipeline
    text     : review string
    rating   : optional star rating (1–5)
    """
    from src.dataset import LABEL_INV

    df = pd.DataFrame({"review_text": [text]})
    proba = pipeline.predict_proba(df)[0]
    label_enc = int(np.argmax(proba))
    confidence = round(float(proba[label_enc]) * 100, 1)

    # Confidence tier — drive UI warning for low-confidence predictions
    if confidence >= 80:
        confidence_tier = "high"
    elif confidence >= 65:
        confidence_tier = "medium"
    else:
        confidence_tier = "low"

    feats = extract_features(text, rating=rating)
    signals = _build_signals(feats)

    return {
        "label": LABEL_INV[label_enc],
        "confidence": confidence,
        "confidence_tier": confidence_tier,
        "probabilities": {
            "genuine": round(float(proba[0]) * 100, 1),
            "fake": round(float(proba[1]) * 100, 1),
        },
        "signals": signals,
    }


def _build_signals(feats: dict) -> list[dict]:
    """
    Translate raw feature values into human-readable signal cards for the UI.
    Returns a list of {label, detail, type} dicts.
    type is 'fake_signal' | 'genuine_signal' | 'neutral'
    """
    signals = []

    # --- Genuine signals ---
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
            "label": f"Mentions specific product features ({int(feats['specificity_score'] * feats['word_count'])} found)",
            "detail": "Specific nouns (battery, screen, sound) signal real experience",
            "type": "genuine_signal",
        })
    if feats["first_person_ratio"] > 0.03:
        signals.append({
            "label": "Uses first-person language (I / my / we)",
            "detail": "Personal pronouns indicate a real buyer's experience",
            "type": "genuine_signal",
        })
    if feats.get("hedge_ratio", 0) > 0.03:
        signals.append({
            "label": "Uses hedging / uncertainty language",
            "detail": "Words like 'maybe', 'seems', 'probably' suggest honest nuance",
            "type": "genuine_signal",
        })
    if feats.get("has_negative", 0):
        signals.append({
            "label": "Mentions at least one negative aspect",
            "detail": "Real reviews almost always note at least one imperfection",
            "type": "genuine_signal",
        })
    if feats.get("has_named_entity", 0):
        signals.append({
            "label": "Contains named entities (brands, models, places)",
            "detail": "Genuine reviews often reference specific product names or brands",
            "type": "genuine_signal",
        })
    if feats.get("noun_density", 0) > 0.25:
        signals.append({
            "label": "High noun density — specific and factual language",
            "detail": "Fact-heavy reviews use more nouns; promotional text uses more adjectives",
            "type": "genuine_signal",
        })

    # --- Fake signals ---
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
    if feats["capital_ratio"] > 0.15:
        signals.append({
            "label": "Many all-caps words (shouting pattern)",
            "detail": "High density of ALL-CAPS words without specific product details is a fake signal",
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
    # Short AND no specific product details — combined signal is meaningful.
    # Short alone is NOT enough; "Works great." could be genuine.
    if feats["is_too_short"] and feats["specificity_score"] == 0:
        signals.append({
            "label": "Very short with zero product-specific details",
            "detail": "Brief reviews that mention no actual product features are uninformative and suspicious",
            "type": "fake_signal",
        })
    elif feats["specificity_score"] == 0 and feats["word_count"] < 20 and not feats["has_contrast"]:
        signals.append({
            "label": "No specific product features mentioned",
            "detail": "Genuine reviews usually reference at least one real detail (size, fit, material, battery, etc.)",
            "type": "fake_signal",
        })
    adj_noun = feats.get("adj_noun_ratio", 0)
    if adj_noun > 2.5:
        signals.append({
            "label": f"Adjective-to-noun ratio is very high ({adj_noun:.1f}×)",
            "detail": "Promotional text piles up adjectives; genuine reviews mention actual nouns",
            "type": "fake_signal",
        })
    if feats.get("short_sent_ratio", 0) > 0.6:
        signals.append({
            "label": "Many very short sentences (terse, slogan-like)",
            "detail": "Fake reviews often read like slogans — short, punchy, context-free",
            "type": "fake_signal",
        })
    if feats.get("has_fake_contrast", 0):
        signals.append({
            "label": "Contrast word used as praise amplifier ('but this is the greatest')",
            "detail": "Genuine 'but' introduces a criticism; here it escalates praise — a fake pattern",
            "type": "fake_signal",
        })
    if feats.get("has_superlative_triplet", 0):
        signals.append({
            "label": "Superlative triplet detected (perfect X, perfect Y, perfect Z)",
            "detail": "Repeating the same superlative across all aspects is a hallmark of scripted fake reviews",
            "type": "fake_signal",
        })
    if feats.get("rating_mismatch", 0):
        signals.append({
            "label": "Rating doesn't match the review text",
            "detail": "5-star review with zero criticism, or low rating with enthusiastic text",
            "type": "fake_signal",
        })

    return signals


def save_model(pipeline: Pipeline, name: str = "model.pkl") -> Path:
    path = MODELS_DIR / name
    joblib.dump(pipeline, path)
    print(f"Model saved: {path}")
    return path


def load_model(name: str = "model.pkl") -> Pipeline:
    path = MODELS_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"No saved model at {path}. Train first.")
    return joblib.load(path)
