"""
train.py
--------
Entry-point to train and evaluate the fake review detector.

Usage
-----
# Train on built-in sample data:
    python train.py

# Train on Amazon Kaggle dataset:
    python train.py --data data/reviews.csv --format amazon

# Train on Yelp spam dataset:
    python train.py --data data/reviews.csv --format yelp

# Train with BERT embeddings (Phase 3):
    python train.py --data data/reviews.csv --format amazon --transformer bert

# Cap sample size (useful for fast testing on large datasets):
    python train.py --data data/reviews.csv --format amazon --max-samples 10000

# Skip cross-validation (faster):
    python train.py --no-cv

# Skip SHAP computation:
    python train.py --no-shap
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.dataset import load_dataset, load_sample_data
from src.pipeline import build_pipeline, train, evaluate, save_model


def parse_args():
    p = argparse.ArgumentParser(description="Train the fake review detector.")
    p.add_argument("--data", type=str, default=None, help="Path to CSV dataset")
    p.add_argument(
        "--format", type=str, default="generic",
        choices=["generic", "amazon", "yelp"],
        help="Dataset format (default: generic)",
    )
    p.add_argument(
        "--classifier", type=str, default="random_forest",
        choices=["random_forest", "xgboost"],
        help="Classifier to use (default: random_forest)",
    )
    p.add_argument(
        "--transformer", type=str, default="tfidf",
        choices=["tfidf", "bert"],
        help="Feature extractor: tfidf (fast) or bert (Phase 3, accurate)",
    )
    p.add_argument("--text-col", type=str, default="review_text")
    p.add_argument("--label-col", type=str, default="label")
    p.add_argument("--model-name", type=str, default="model.pkl")
    p.add_argument("--max-samples", type=int, default=None,
                   help="Cap total samples (stratified). Useful for large datasets.")
    p.add_argument("--no-cv", action="store_true",
                   help="Skip cross-validation (faster training)")
    p.add_argument("--no-shap", action="store_true",
                   help="Skip SHAP computation after evaluation")
    p.add_argument("--no-calibrate", action="store_true",
                   help="Disable CalibratedClassifierCV (use raw classifier probabilities)")
    return p.parse_args()


def main():
    args = parse_args()

    print("=== Fake Review Detector - Training ===\n")
    print(f"Transformer : {args.transformer}")
    print(f"Classifier  : {args.classifier}")
    print(f"Calibrated  : {not args.no_calibrate}")
    print(f"Cross-val   : {not args.no_cv}\n")

    if args.data:
        X_train, X_test, y_train, y_test = load_dataset(
            args.data,
            text_col=args.text_col,
            label_col=args.label_col,
            fmt=args.format,
            max_samples=args.max_samples,
        )
    else:
        print("No dataset provided - using built-in sample data.")
        X_train, X_test, y_train, y_test = load_sample_data()

    print(f"Train samples : {len(X_train)}")
    print(f"Test  samples : {len(X_test)}")

    model = build_pipeline(
        classifier=args.classifier,
        transformer=args.transformer,
        calibrate=not args.no_calibrate,
    )

    train(model, X_train, y_train, run_cv=not args.no_cv)

    print("\nEvaluating on test set...")
    evaluate(model, X_test, y_test, save_shap=not args.no_shap)

    save_model(model, args.model_name)
    print("\nDone. Run: python app/app.py  to start the web interface.")


if __name__ == "__main__":
    main()
