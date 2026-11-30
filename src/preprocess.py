"""
preprocess.py
-------------
Text cleaning and deep NLP feature extraction for fake review detection.

Phase 2 features added:
  - Specificity score     (product-specific nouns vs vague adjectives)
  - Temporal references   ("after 2 weeks", "day 3", "still working")
  - Contradiction signals ("but", "however", "though", "although")
  - Generic adjective density (hallmark of fake reviews)
  - First-person pronoun ratio (genuine buyers say "I noticed...")
  - Sentiment extremity   (fake reviews are almost always extreme)
  - Repetition score      (fake reviews repeat the same words)
"""

import re
import string
import nltk
import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download required NLTK data on first use
for pkg in ("stopwords", "wordnet", "averaged_perceptron_tagger_eng", "punkt", "punkt_tab"):
    try:
        if pkg.startswith("averaged"):
            nltk.data.find(f"taggers/{pkg}")
        else:
            nltk.data.find(f"tokenizers/{pkg}" if "punkt" in pkg else f"corpora/{pkg}")
    except LookupError:
        nltk.download(pkg, quiet=True)

_STOP = set(stopwords.words("english"))
_LEMMA = WordNetLemmatizer()

# --- Fake review signal words ---
_GENERIC_ADJECTIVES = {
    "amazing", "incredible", "awesome", "fantastic", "wonderful", "perfect",
    "excellent", "outstanding", "superb", "brilliant", "magnificent", "fabulous",
    "unbelievable", "extraordinary", "phenomenal", "exceptional", "best", "great",
    "love", "loved", "lovely", "gorgeous", "mind", "blowing", "wow", "omg",
    "flawless", "immaculate", "impeccable", "ideal", "ultimate", "supreme",
}

# --- Genuine review signal words ---
_TEMPORAL_PATTERNS = re.compile(
    r"\b(after|since|within|day|week|month|hour|minute|still|already|yet|so far|"
    r"day \d|week \d|\d+ day|\d+ week|\d+ month|\d+ hour)\b",
    re.IGNORECASE,
)
_CONTRAST_PATTERNS = re.compile(
    r"\b(but|however|though|although|despite|except|unfortunately|yet|still|whereas|"
    r"on the other hand|not perfect|could be better|could have been|minor|slightly|"
    r"bit|little|issue|problem|complaint|drawback|downside|cons?)\b",
    re.IGNORECASE,
)
_FIRST_PERSON = re.compile(
    r"\b(i|my|me|mine|myself|we|our|ours|ourselves)\b", re.IGNORECASE
)
_SPECIFIC_NOUNS = re.compile(
    r"\b(battery|screen|sound|bass|treble|volume|camera|lens|zoom|build|plastic|metal|"
    r"weight|size|fit|comfort|strap|cable|wire|port|button|switch|keyboard|touchpad|"
    r"display|resolution|brightness|contrast|speaker|microphone|charging|delivery|"
    r"packaging|smell|taste|texture|colour|color|design|durability|quality|performance|"
    r"speed|temperature|noise|vibration|brightness|clarity|sharpness|waterproof|"
    r"warranty|service|support|installation|setup|manual|instructions)\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Basic text cleaning
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """Lowercase, remove punctuation/numbers, lemmatize, strip stopwords."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)       # remove URLs
    text = re.sub(r"\d+", "", text)                   # remove digits
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = text.split()
    tokens = [_LEMMA.lemmatize(t) for t in tokens if t not in _STOP and len(t) > 2]
    return " ".join(tokens)


# ---------------------------------------------------------------------------
# Phase 1 + Phase 2 feature extraction
# ---------------------------------------------------------------------------

def extract_features(text: str) -> dict:
    """
    Returns a dict of 20 hand-crafted features that signal fake vs genuine reviews.

    Genuine signals  → temporal references, contrast words, first-person pronouns,
                       specific product nouns, balanced sentiment
    Fake signals     → generic adjectives, exclamation marks, capital letters,
                       extreme positive sentiment, low lexical diversity, repetition
    """
    raw = str(text)
    words = raw.split()
    word_count = max(len(words), 1)
    lower = raw.lower()
    lower_words = lower.split()

    # ----- Phase 1: basic stylometric -----
    char_count = len(raw)
    exclamation_density = raw.count("!") / word_count
    question_density = raw.count("?") / word_count
    capital_ratio = sum(1 for c in raw if c.isupper()) / max(char_count, 1)
    avg_word_length = float(np.mean([len(w) for w in words])) if words else 0.0
    unique_word_ratio = len(set(lower_words)) / word_count

    # ----- Phase 2: linguistic authenticity signals -----

    # Generic adjective density (fake signal)
    generic_adj_count = sum(1 for w in lower_words if w in _GENERIC_ADJECTIVES)
    generic_adj_density = generic_adj_count / word_count

    # Temporal reference presence (genuine signal)
    temporal_count = len(_TEMPORAL_PATTERNS.findall(raw))
    has_temporal = int(temporal_count > 0)

    # Contrast/contradiction presence (genuine signal - balanced review)
    contrast_count = len(_CONTRAST_PATTERNS.findall(raw))
    has_contrast = int(contrast_count > 0)

    # First-person pronoun ratio (genuine signal - personal experience)
    first_person_count = len(_FIRST_PERSON.findall(raw))
    first_person_ratio = first_person_count / word_count

    # Product-specific noun density (genuine signal - specific knowledge)
    specific_noun_count = len(_SPECIFIC_NOUNS.findall(raw))
    specificity_score = specific_noun_count / word_count

    # Sentiment extremity: ratio of generic adjectives to total adjectives
    # High value = fake (vague enthusiasm), low = genuine (measured)
    sentiment_extremity = generic_adj_count / max(specific_noun_count + generic_adj_count, 1)

    # Word repetition score (fake reviews repeat same words)
    if len(lower_words) > 1:
        from collections import Counter
        counts = Counter(lower_words)
        repetition_score = sum(c - 1 for c in counts.values()) / word_count
    else:
        repetition_score = 0.0

    # Review length adequacy (very short reviews are suspicious)
    is_too_short = int(word_count < 8)
    is_adequate_length = int(15 <= word_count <= 150)

    # Punctuation abuse (multiple !! or ??? = fake signal)
    multi_exclaim = len(re.findall(r"!{2,}", raw))
    multi_question = len(re.findall(r"\?{2,}", raw))

    return {
        # Phase 1
        "char_count": char_count,
        "word_count": word_count,
        "exclamation_density": exclamation_density,
        "question_density": question_density,
        "capital_ratio": capital_ratio,
        "avg_word_length": avg_word_length,
        "unique_word_ratio": unique_word_ratio,
        # Phase 2
        "generic_adj_density": generic_adj_density,
        "has_temporal": has_temporal,
        "has_contrast": has_contrast,
        "first_person_ratio": first_person_ratio,
        "specificity_score": specificity_score,
        "sentiment_extremity": sentiment_extremity,
        "repetition_score": repetition_score,
        "is_too_short": is_too_short,
        "is_adequate_length": is_adequate_length,
        "multi_exclaim": multi_exclaim,
        "multi_question": multi_question,
        "temporal_count": temporal_count,
        "contrast_count": contrast_count,
    }


def build_feature_df(df: pd.DataFrame, text_col: str = "review_text") -> pd.DataFrame:
    """Apply extract_features row-wise and return a DataFrame."""
    return pd.DataFrame(df[text_col].apply(extract_features).tolist())


def get_feature_names() -> list[str]:
    """Returns the ordered list of feature names (matches extract_features output)."""
    return list(extract_features("sample text").keys())
