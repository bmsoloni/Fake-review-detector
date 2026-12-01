"""
tests/test_preprocess.py
------------------------
Unit tests for the feature extraction pipeline.

Run with:
    python -m pytest tests/ -v
"""

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.preprocess import extract_features, clean_text, get_feature_names


# ---------------------------------------------------------------------------
# clean_text
# ---------------------------------------------------------------------------

class TestCleanText:
    def test_lowercases(self):
        assert clean_text("HELLO WORLD").islower()

    def test_removes_urls(self):
        result = clean_text("Visit http://example.com for details")
        assert "http" not in result
        assert "example" not in result

    def test_removes_digits(self):
        result = clean_text("3 weeks ago I bought this product")
        assert "3" not in result

    def test_removes_stopwords(self):
        result = clean_text("the product is very good")
        assert "the" not in result
        assert "is" not in result

    def test_returns_string(self):
        assert isinstance(clean_text("some text"), str)

    def test_empty_string(self):
        result = clean_text("")
        assert isinstance(result, str)


# ---------------------------------------------------------------------------
# extract_features — return type and completeness
# ---------------------------------------------------------------------------

class TestExtractFeaturesShape:
    def test_returns_dict(self):
        result = extract_features("This is a sample review text for testing.")
        assert isinstance(result, dict)

    def test_feature_count_matches_names(self):
        result = extract_features("Sample text for testing purposes here.")
        names = get_feature_names()
        assert set(result.keys()) == set(names)

    def test_all_values_are_numeric(self):
        result = extract_features("Battery lasts 6 hours but sound is weak.")
        for key, val in result.items():
            assert isinstance(val, (int, float)), f"Feature '{key}' is not numeric: {val}"

    def test_no_negative_values_for_counts(self):
        result = extract_features("Battery lasts 6 hours but sound is weak.")
        count_keys = [
            "char_count", "word_count", "multi_exclaim", "multi_question",
            "temporal_count", "contrast_count", "sent_count",
        ]
        for key in count_keys:
            assert result[key] >= 0, f"Count feature '{key}' is negative"


# ---------------------------------------------------------------------------
# Genuine signal features
# ---------------------------------------------------------------------------

class TestGenuineSignals:
    GENUINE_REVIEW = (
        "Battery lasts around 6 hours with moderate use. "
        "However, the charging takes 2 hours. "
        "Build quality is decent but plastic feels cheap. "
        "I noticed the screen is quite bright."
    )

    def test_has_contrast_detected(self):
        f = extract_features(self.GENUINE_REVIEW)
        assert f["has_contrast"] == 1

    def test_has_temporal_detected(self):
        f = extract_features(self.GENUINE_REVIEW)
        assert f["has_temporal"] == 1

    def test_first_person_ratio_nonzero(self):
        f = extract_features(self.GENUINE_REVIEW)
        assert f["first_person_ratio"] > 0

    def test_specificity_score_nonzero(self):
        f = extract_features(self.GENUINE_REVIEW)
        assert f["specificity_score"] > 0

    def test_has_negative_detected(self):
        f = extract_features("The battery is good but build quality feels cheap.")
        assert f["has_negative"] == 1

    def test_hedge_ratio_nonzero(self):
        f = extract_features("I think the product is probably good, seems reliable.")
        assert f["hedge_ratio"] > 0

    def test_adequate_length(self):
        f = extract_features(self.GENUINE_REVIEW)
        assert f["is_adequate_length"] == 1
        assert f["is_too_short"] == 0


# ---------------------------------------------------------------------------
# Fake signal features
# ---------------------------------------------------------------------------

class TestFakeSignals:
    FAKE_REVIEW = "This product is absolutely amazing! BEST PURCHASE EVER!!! WOW WOW WOW!!!"

    def test_generic_adj_density_high(self):
        f = extract_features(self.FAKE_REVIEW)
        assert f["generic_adj_density"] > 0.1

    def test_multi_exclaim_detected(self):
        f = extract_features(self.FAKE_REVIEW)
        assert f["multi_exclaim"] > 0

    def test_capital_ratio_high(self):
        f = extract_features(self.FAKE_REVIEW)
        assert f["capital_ratio"] > 0.08

    def test_sentiment_extremity_high(self):
        f = extract_features(self.FAKE_REVIEW)
        assert f["sentiment_extremity"] > 0.5

    def test_no_contrast(self):
        f = extract_features(self.FAKE_REVIEW)
        assert f["has_contrast"] == 0

    def test_no_temporal(self):
        f = extract_features(self.FAKE_REVIEW)
        assert f["has_temporal"] == 0


# ---------------------------------------------------------------------------
# Short review
# ---------------------------------------------------------------------------

class TestShortReview:
    def test_is_too_short_flag(self):
        f = extract_features("Great product!")
        assert f["is_too_short"] == 1

    def test_adequate_length_false_for_short(self):
        f = extract_features("Great!")
        assert f["is_adequate_length"] == 0

    def test_word_count_minimum_1(self):
        f = extract_features("")
        assert f["word_count"] >= 1  # protected by max(..., 1)


# ---------------------------------------------------------------------------
# POS-based features (Phase 5)
# ---------------------------------------------------------------------------

class TestPOSFeatures:
    def test_adj_noun_ratio_returned(self):
        f = extract_features("Battery life is poor but the screen is excellent.")
        assert "adj_noun_ratio" in f
        assert f["adj_noun_ratio"] >= 0

    def test_noun_density_returned(self):
        f = extract_features("Battery life is poor but the screen is excellent.")
        assert "noun_density" in f
        assert 0 <= f["noun_density"] <= 1

    def test_sent_count_at_least_1(self):
        f = extract_features("Battery lasts 6 hours. Screen is sharp.")
        assert f["sent_count"] >= 1

    def test_avg_sent_length_positive(self):
        f = extract_features("Battery lasts 6 hours. Screen is sharp.")
        assert f["avg_sent_length"] > 0


# ---------------------------------------------------------------------------
# Rating mismatch feature
# ---------------------------------------------------------------------------

class TestRatingMismatch:
    def test_no_mismatch_when_rating_none(self):
        f = extract_features("Amazing product! Best ever!! Perfect!!", rating=None)
        assert f["rating_mismatch"] == 0.0

    def test_mismatch_detected_for_5star_no_negatives(self):
        f = extract_features(
            "Amazing perfect product!! Best ever!! Absolutely love it!!",
            rating=5.0,
        )
        # Dense generic adjectives, no negatives, 5-star → mismatch
        assert f["rating_mismatch"] == 1.0

    def test_no_mismatch_for_balanced_5star(self):
        f = extract_features(
            "Battery lasts 6 hours but the plastic feels a bit cheap.",
            rating=5.0,
        )
        # Has contrast/negatives → no mismatch
        assert f["rating_mismatch"] == 0.0


# ---------------------------------------------------------------------------
# get_feature_names
# ---------------------------------------------------------------------------

class TestGetFeatureNames:
    def test_returns_list(self):
        names = get_feature_names()
        assert isinstance(names, list)

    def test_no_duplicates(self):
        names = get_feature_names()
        assert len(names) == len(set(names))

    def test_known_features_present(self):
        names = get_feature_names()
        for expected in [
            "word_count", "has_contrast", "has_temporal", "generic_adj_density",
            "adj_noun_ratio", "sent_count", "hedge_ratio", "has_negative",
            "rating_mismatch",
        ]:
            assert expected in names, f"Expected feature '{expected}' not found"
