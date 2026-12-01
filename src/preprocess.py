"""
preprocess.py
-------------
Text cleaning and deep NLP feature extraction for fake review detection.

Phase 2 features:
  - Specificity score     (product-specific nouns vs vague adjectives)
  - Temporal references   ("after 2 weeks", "day 3", "still working")
  - Contradiction signals ("but", "however", "though", "although")
  - Generic adjective density (hallmark of fake reviews)
  - First-person pronoun ratio (genuine buyers say "I noticed...")
  - Sentiment extremity   (fake reviews are almost always extreme)
  - Repetition score      (fake reviews repeat the same words)

Phase 5 (new) features:
  - POS tag ratios        (adj/noun ratio — fake = more adjectives)
  - Sentence-level stats  (avg sentence length, sentence count)
  - Named entity presence (genuine reviews name real things)
  - Rating mismatch       (5-star review saying "okay" = suspicious)
  - Avg word length       (refined)
"""

import re
import string
from collections import Counter

import nltk
import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download required NLTK data on first use
for _pkg in (
    "stopwords", "wordnet", "averaged_perceptron_tagger_eng",
    "punkt", "punkt_tab", "maxent_ne_chunker", "words",
):
    try:
        if _pkg.startswith("averaged"):
            nltk.data.find(f"taggers/{_pkg}")
        elif _pkg in ("maxent_ne_chunker",):
            nltk.data.find(f"chunkers/{_pkg}")
        elif _pkg in ("words",):
            nltk.data.find(f"corpora/{_pkg}")
        else:
            nltk.data.find(
                f"tokenizers/{_pkg}" if "punkt" in _pkg else f"corpora/{_pkg}"
            )
    except LookupError:
        nltk.download(_pkg, quiet=True)

_STOP = set(stopwords.words("english"))
_LEMMA = WordNetLemmatizer()

# ---------------------------------------------------------------------------
# Signal word lists
# ---------------------------------------------------------------------------

_GENERIC_ADJECTIVES = {
    # Extreme superlatives — specific to promotional/fake language
    # NOTE: common words like "great", "good", "nice", "fine", "bad" are intentionally
    # excluded — they appear just as often in genuine reviews.
    "amazing", "incredible", "awesome", "fantastic", "wonderful", "perfect",
    "excellent", "outstanding", "superb", "brilliant", "magnificent", "fabulous",
    "unbelievable", "extraordinary", "phenomenal", "exceptional",
    "greatest", "finest",
    "loved", "gorgeous", "blowing", "wow", "omg",
    "flawless", "immaculate", "impeccable", "ultimate", "supreme",
    # Fake-specific amplifiers — almost never appear alone in genuine reviews
    "mindblowing", "lifechanging", "gamechanger", "musthave", "mustbuy",
}

_TEMPORAL_PATTERNS = re.compile(
    r"\b(after|since|within|days?|weeks?|months?|hours?|minutes?|still|already|yet|so far|"
    r"day \d|week \d|\d+ days?|\d+ weeks?|\d+ months?|\d+ hours?)\b",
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
    r"warranty|service|support|installation|setup|manual|instructions|"
    # Footwear / apparel specific
    r"sole|lace|laces|toe|heel|insole|outsole|midsole|foam|rubber|sneaker|sneakers|"
    r"shoe|shoes|boot|boots|sandal|sandals|upper|footbed|arch|grip|traction|cushion|"
    r"cushioning|padding|breathable|breathability|width|narrow|wide|fit|sizing|"
    # Food / household
    r"flavor|flavour|ingredient|ingredients|texture|shelf|expiry|aroma|"
    # General product parts
    r"material|fabric|stitch|seam|zip|zipper|pocket|sleeve|collar|hem|band|buckle|"
    r"hinge|frame|lid|cap|handle|knob|dial|connector|adapter|slot)\b",
    re.IGNORECASE,
)

# Hedge / uncertainty words common in honest reviews
_HEDGE_WORDS = re.compile(
    r"\b(maybe|perhaps|seems|seems like|appears|kind of|sort of|not sure|I think|"
    r"probably|might|could|should|would|fairly|quite|rather|somewhat|mostly)\b",
    re.IGNORECASE,
)

# Negative sentiment phrases common in genuine (balanced) reviews
_NEGATIVE_PHRASES = re.compile(
    r"\b(not good|not great|bad|poor|disappointing|disappoints|fail|fails|broke|broken|"
    r"cheap|flimsy|slow|loud|small|big|heavy|short|weak|dull|dim|scratched|damaged|"
    r"missing|wrong|late|delayed|expensive|overpriced|waste|regret|issue|problem|"
    r"complaint|drawback|downside|unfortunately|however could|not perfect|not great|"
    r"could be better|could have been better|bit disappointing|slightly)\b",
    re.IGNORECASE,
)

# Fake contrast pattern: "but this is [superlative]" — fake reviews use "but" as a
# rhetorical device to amplify praise, not to express criticism.
_FAKE_CONTRAST = re.compile(
    r"\bbut\s+(this|it|the product|everything).{0,40}(greatest|best|perfect|amazing|"
    r"incredible|excellent|outstanding|superb|fantastic|wonderful|awesome|changed)",
    re.IGNORECASE,
)

# Superlative triplet: "perfect X, perfect Y, perfect Z" — repetitive uniform praise
_SUPERLATIVE_TRIPLET = re.compile(
    r"\b(perfect|excellent|amazing|great|best|outstanding)\s+\w+[,.]?\s+"
    r"(perfect|excellent|amazing|great|best|outstanding)\s+\w+[,.]?\s+"
    r"(perfect|excellent|amazing|great|best|outstanding)\s+\w+",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Basic text cleaning
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """Lowercase, remove punctuation/numbers, lemmatize, strip stopwords."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = text.split()
    tokens = [_LEMMA.lemmatize(t) for t in tokens if t not in _STOP and len(t) > 2]
    return " ".join(tokens)


# ---------------------------------------------------------------------------
# Phase 1 + Phase 2 + Phase 5 feature extraction
# ---------------------------------------------------------------------------

def extract_features(text: str, rating: float = None) -> dict:
    """
    Returns a dict of hand-crafted features that signal fake vs genuine reviews.

    Parameters
    ----------
    text   : raw review string
    rating : optional star rating (1–5); enables rating-mismatch feature

    Genuine signals  → temporal references, contrast words, first-person pronouns,
                       specific product nouns, balanced sentiment, hedge words,
                       negative phrases, NE presence
    Fake signals     → generic adjectives, exclamation marks, capital letters,
                       extreme positive sentiment, low lexical diversity, repetition,
                       high adj/noun ratio, very short sentences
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

    # Count fully-uppercase words (length >= 2) rather than raw character ratio.
    # This avoids penalising genuine reviewers who capitalise for emphasis (e.g. "NARROW").
    # We only use it as a fake signal when there are few specific nouns alongside.
    all_caps_words = sum(1 for w in words if len(w) >= 2 and w.isupper() and w.isalpha())
    capital_ratio = all_caps_words / word_count

    avg_word_length = float(np.mean([len(w) for w in words])) if words else 0.0
    unique_word_ratio = len(set(lower_words)) / word_count

    # ----- Phase 2: linguistic authenticity signals -----
    generic_adj_count = sum(1 for w in lower_words if w in _GENERIC_ADJECTIVES)
    generic_adj_density = generic_adj_count / word_count

    temporal_count = len(_TEMPORAL_PATTERNS.findall(raw))
    has_temporal = int(temporal_count > 0)

    contrast_count = len(_CONTRAST_PATTERNS.findall(raw))
    has_contrast = int(contrast_count > 0)

    first_person_count = len(_FIRST_PERSON.findall(raw))
    first_person_ratio = first_person_count / word_count

    specific_noun_count = len(_SPECIFIC_NOUNS.findall(raw))
    specificity_score = specific_noun_count / word_count

    sentiment_extremity = generic_adj_count / max(
        specific_noun_count + generic_adj_count, 1
    )

    if len(lower_words) > 1:
        counts = Counter(lower_words)
        repetition_score = sum(c - 1 for c in counts.values()) / word_count
    else:
        repetition_score = 0.0

    is_too_short = int(word_count < 8)
    is_adequate_length = int(15 <= word_count <= 150)

    multi_exclaim = len(re.findall(r"!{2,}", raw))
    multi_question = len(re.findall(r"\?{2,}", raw))

    # Fake contrast: "but this is the greatest" (praise amplifier, not real criticism)
    has_fake_contrast = int(bool(_FAKE_CONTRAST.search(raw)))

    # Superlative triplet: "perfect quality, perfect delivery, perfect everything"
    has_superlative_triplet = int(bool(_SUPERLATIVE_TRIPLET.search(raw)))

    # ----- Phase 5: new features -----

    # POS tagging — adj/noun ratio (fake reviews are adjective-heavy)
    try:
        tokens_pos = nltk.pos_tag(nltk.word_tokenize(raw))
        adj_count = sum(1 for _, tag in tokens_pos if tag in ("JJ", "JJR", "JJS"))
        noun_count = sum(1 for _, tag in tokens_pos if tag in ("NN", "NNS", "NNP", "NNPS"))
        adj_noun_ratio = adj_count / max(noun_count, 1)
        noun_density = noun_count / word_count
        adj_density_pos = adj_count / word_count
    except Exception:
        adj_noun_ratio = 0.0
        noun_density = 0.0
        adj_density_pos = 0.0

    # Sentence-level stats
    try:
        sentences = nltk.sent_tokenize(raw)
        sent_count = len(sentences)
        avg_sent_length = word_count / max(sent_count, 1)
        # Very short sentences (< 4 words avg) = terse fake-style pattern
        short_sent_ratio = sum(
            1 for s in sentences if len(s.split()) < 4
        ) / max(sent_count, 1)
    except Exception:
        sent_count = 1
        avg_sent_length = float(word_count)
        short_sent_ratio = 0.0

    # Hedge / uncertainty words (genuine reviewers hedge more)
    hedge_count = len(_HEDGE_WORDS.findall(raw))
    hedge_ratio = hedge_count / word_count

    # Negative phrases (genuine balanced reviews mention negatives)
    negative_count = len(_NEGATIVE_PHRASES.findall(raw))
    has_negative = int(negative_count > 0)
    negative_ratio = negative_count / word_count

    # Named entity presence (genuine reviews often mention real brands/places)
    try:
        ne_tree = nltk.ne_chunk(tokens_pos, binary=True)
        ne_count = sum(1 for subtree in ne_tree if hasattr(subtree, "label"))
        has_named_entity = int(ne_count > 0)
    except Exception:
        ne_count = 0
        has_named_entity = 0

    # Rating mismatch: 5-star review with mostly hedge/negative words = suspicious
    # rating=None means feature is not available → 0 (neutral)
    rating_mismatch = 0.0
    if rating is not None:
        try:
            r = float(rating)
            # Genuine signal: high rating + lots of negatives = suspicious
            # Genuine signal: low rating + lots of generic adj = suspicious
            positive_score = generic_adj_density
            negative_score = negative_ratio + (contrast_count / word_count)
            if r >= 4.5 and negative_score < 0.01 and positive_score > 0.1:
                rating_mismatch = 1.0   # uniformly positive 5-star = fake signal
            elif r <= 2.0 and positive_score > 0.15:
                rating_mismatch = 1.0   # low rating but enthusiastic text = odd
        except (TypeError, ValueError):
            pass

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
        "has_fake_contrast": has_fake_contrast,
        "has_superlative_triplet": has_superlative_triplet,
        # Phase 5
        "adj_noun_ratio": adj_noun_ratio,
        "noun_density": noun_density,
        "adj_density_pos": adj_density_pos,
        "sent_count": sent_count,
        "avg_sent_length": avg_sent_length,
        "short_sent_ratio": short_sent_ratio,
        "hedge_ratio": hedge_ratio,
        "has_negative": has_negative,
        "negative_ratio": negative_ratio,
        "has_named_entity": has_named_entity,
        "ne_count": ne_count,
        "rating_mismatch": rating_mismatch,
    }


def build_feature_df(
    df: pd.DataFrame,
    text_col: str = "review_text",
    rating_col: str = None,
) -> pd.DataFrame:
    """Apply extract_features row-wise and return a DataFrame."""
    if rating_col and rating_col in df.columns:
        return pd.DataFrame(
            df.apply(
                lambda row: extract_features(row[text_col], rating=row[rating_col]),
                axis=1,
            ).tolist()
        )
    return pd.DataFrame(df[text_col].apply(extract_features).tolist())


def get_feature_names() -> list[str]:
    """Returns the ordered list of feature names (matches extract_features output)."""
    return list(extract_features("sample text").keys())
