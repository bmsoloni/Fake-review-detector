"""
dataset.py
----------
Load, validate, and split the review dataset.

Supports multiple real-world dataset formats:

  1. Generic CSV (default):
       review_text  : str  - the review body
       label        : str  - "genuine" | "fake"

  2. Amazon Fake Reviews (Kaggle):
       text_          : review text
       label          : "CG" (computer-generated/fake) | "OR" (original/genuine)

  3. Yelp Spam Dataset (Mukherjee et al.):
       review/text    : review text
       flagged        : "Y" (spam/fake) | "N" (genuine)

Pass --format amazon / --format yelp to train.py to auto-map these schemas.
"""

import pandas as pd
from sklearn.model_selection import train_test_split

LABEL_MAP = {"genuine": 0, "fake": 1}
LABEL_INV = {v: k for k, v in LABEL_MAP.items()}


# ---------------------------------------------------------------------------
# Format-specific loaders
# ---------------------------------------------------------------------------

def _load_amazon(path: str) -> pd.DataFrame:
    """
    Amazon Kaggle fake review dataset.
    Columns: category, rating, label, text_
    label: 'CG' = computer-generated (fake), 'OR' = original (genuine)
    """
    df = pd.read_csv(path)
    df = df[["text_", "label"]].dropna()
    df = df.rename(columns={"text_": "review_text"})
    df["label"] = df["label"].str.strip().str.upper()
    df["label"] = df["label"].map({"CG": "fake", "OR": "genuine"})
    df = df.dropna(subset=["label"])
    return df


def _load_yelp(path: str) -> pd.DataFrame:
    """
    Yelp spam dataset CSV.
    Columns include: date, reviewerID, asin, reviewText, overall, flagged
    flagged: 'Y' = spam/fake, 'N' = genuine
    """
    df = pd.read_csv(path)
    # Try common column name variants
    text_col = next((c for c in df.columns if "text" in c.lower() or "review" in c.lower()), None)
    flag_col = next((c for c in df.columns if "flag" in c.lower() or "spam" in c.lower()), None)
    if not text_col or not flag_col:
        raise ValueError(
            f"Could not auto-detect columns in Yelp dataset. Columns: {list(df.columns)}"
        )
    df = df[[text_col, flag_col]].dropna()
    df = df.rename(columns={text_col: "review_text", flag_col: "flag"})
    df["label"] = df["flag"].str.strip().str.upper().map({"Y": "fake", "N": "genuine"})
    df = df.dropna(subset=["label"])
    return df[["review_text", "label"]]


def _load_generic(path: str, text_col: str, label_col: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in (text_col, label_col):
        if col not in df.columns:
            raise ValueError(
                f"Column '{col}' not found. Available: {list(df.columns)}"
            )
    df = df[[text_col, label_col]].dropna()
    df = df.rename(columns={text_col: "review_text", label_col: "label"})
    df["label"] = df["label"].str.lower().str.strip()
    unknown = set(df["label"].unique()) - set(LABEL_MAP.keys())
    if unknown:
        raise ValueError(
            f"Unknown label values: {unknown}. Expected: {set(LABEL_MAP.keys())}"
        )
    return df


# ---------------------------------------------------------------------------
# Public loader
# ---------------------------------------------------------------------------

def load_dataset(
    path: str,
    text_col: str = "review_text",
    label_col: str = "label",
    fmt: str = "generic",
    test_size: float = 0.2,
    random_state: int = 42,
    max_samples: int = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Parameters
    ----------
    path         : path to CSV
    text_col     : text column name (generic only)
    label_col    : label column name (generic only)
    fmt          : 'generic' | 'amazon' | 'yelp'
    test_size    : fraction for test split
    max_samples  : cap dataset size (useful for large datasets during dev)

    Returns
    -------
    X_train, X_test : DataFrames with 'review_text' column
    y_train, y_test : Series with 0=genuine, 1=fake
    """
    print(f"Loading dataset [{fmt}] from: {path}")

    if fmt == "amazon":
        df = _load_amazon(path)
    elif fmt == "yelp":
        df = _load_yelp(path)
    else:
        df = _load_generic(path, text_col, label_col)

    df["label_enc"] = df["label"].map(LABEL_MAP)
    df = df.dropna(subset=["label_enc"])

    if max_samples:
        # Stratified subsample
        df = df.groupby("label", group_keys=False).apply(
            lambda g: g.sample(min(len(g), max_samples // 2), random_state=random_state)
        ).reset_index(drop=True)

    print(f"  Total samples  : {len(df)}")
    print(f"  Genuine        : {(df['label'] == 'genuine').sum()}")
    print(f"  Fake           : {(df['label'] == 'fake').sum()}")

    X = df[["review_text"]]
    y = df["label_enc"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test


def load_sample_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Expanded built-in sample with realistic e-commerce reviews
    (balanced, genuine ones mirror what a real Flipkart/Amazon buyer writes).
    """
    records = [
        # --- GENUINE: short reviews that are still real (short ≠ fake) ---
        ("Good product, fast delivery.", "genuine"),
        ("Works as expected. No complaints so far.", "genuine"),
        ("Nice quality for the price. Fits well.", "genuine"),
        ("Comfortable and lightweight. Happy with the purchase.", "genuine"),
        ("Decent build. The cable is a bit short but overall fine.", "genuine"),
        # --- GENUINE (balanced, specific, honest) ---
        ("Product is good but the sound is a bit less, you can manage it though.", "genuine"),
        ("The item arrived on time. Build quality is decent but plastic feels cheap.", "genuine"),
        ("Battery lasts around 6 hours with moderate use. Charging takes 2 hours.", "genuine"),
        ("Screen resolution is sharp. However the brightness could be better outdoors.", "genuine"),
        ("Good value for the price. Setup instructions were a bit confusing at first.", "genuine"),
        ("Works fine after 3 weeks. The zip broke on day 1 but I managed with tape.", "genuine"),
        ("Comfortable to wear for long hours. The headband gets tight after 2 hrs.", "genuine"),
        ("Delivery was fast. Product matches the description mostly, minor colour difference.", "genuine"),
        ("Sound quality is average compared to competitors at this price. Bass is weak.", "genuine"),
        ("Bought this for my kid. Good build, though a few buttons are a bit stiff.", "genuine"),
        ("Works as advertised. Nothing extraordinary but gets the job done daily.", "genuine"),
        ("The smell was strong initially but faded after a few days. Quality is okay.", "genuine"),
        ("I have been using this for 2 weeks now. The strap broke but the core unit works fine.", "genuine"),
        ("Not bad for the price. The camera is decent but nothing special compared to competitors.", "genuine"),
        ("Bought it last month. Screen is clear but I wish the battery lasted longer than 4 hours.", "genuine"),
        ("It does the job. The setup was confusing and the manual is poorly written.", "genuine"),
        ("Fits well and is comfortable. However the material feels a bit thin for winter use.", "genuine"),
        ("Delivery took longer than expected. The product itself is fine, build quality is average.", "genuine"),
        ("I use it daily. The buttons are a bit stiff at first but loosen up after a week.", "genuine"),
        ("Decent product overall. The charging cable is too short though, only about 30cm.", "genuine"),
        ("Works well for basic use. I noticed some lag when multitasking which is a bit annoying.", "genuine"),
        ("Colour is slightly different from the photos but otherwise matches the description.", "genuine"),
        ("Good noise cancellation for the price. Mic quality is average, not great for calls.", "genuine"),
        ("The fan is a bit loud under heavy load. Performance is solid though for everyday tasks.", "genuine"),
        # Genuine reviews with casual caps / emoji / slang (authentic internet writing style)
        ("For my size I ordered UK 10 but they were quite narrow at the toe box, like they didn't fit my GIANT foot but yeah THEY ARE QUITE GOOD BUT NARROW SHOE BOX FOR SOME PEOPLE. Sole is fine, laces are fine. Good material from Puma, better than Campus in this range.", "genuine"),
        ("Shoes are quite lightweight compared to other shoes in the market but if you need a more good sole rubber thing you can go with Adidas. Nice for casual use.", "genuine"),
        ("Bought this for ₹1500. Puma Soft Foam is decent for a beginner sneaker. The all-white colour will get dirty fast but you can get a cleaner for ₹200-300.", "genuine"),
        ("IDK much about EVA material but the shoe feels light and comfortable. Toe box is a bit narrow for wide feet. Build quality is okay for the price.", "genuine"),
        ("Honestly the grip is not great on wet surfaces. The cushioning is decent but nothing special. Good for casual wear, not for running.", "genuine"),
        ("Heel support is average. The laces are decent quality. Looks good but the insole feels thin after a month of daily use.", "genuine"),
        ("Fits true to size for narrow feet. The rubber sole is firm. No issues with stitching so far. Would say it is good value for the price.", "genuine"),
        ("Comfortable for the first few days. The foam started feeling a bit flat after 3 weeks. Expected better durability at this price point.", "genuine"),
        # --- FAKE: subtle patterns (first-person + contrast word + zero real criticism) ---
        ("I have bought many products online, but this is by far the greatest product in history. Perfect quality, perfect delivery, perfect everything.", "fake"),
        ("I've tried so many brands, but nothing compares to this. Best purchase I have ever made in my life.", "fake"),
        ("Received it yesterday and I'm already sure it's the best product available on the market. Highly recommend to all my friends and family.", "fake"),
        ("I was skeptical at first, but after using it once I can say this is absolutely life changing. Everyone needs this product immediately.", "fake"),
        ("I shop online a lot but this is by far the most amazing thing I have ever bought. Perfect in every single way.", "fake"),
        ("Tried many similar products but this one completely blew my mind. Outstanding quality, outstanding packaging, outstanding service.", "fake"),
        ("I didn't expect much, but this product completely exceeded every single one of my expectations. Highly recommend to everyone!", "fake"),
        # --- FAKE: vague uniform praise, all aspects equally "excellent" ---
        ("Excellent product. Excellent service. Excellent quality. Excellent packaging. Excellent seller.", "fake"),
        ("Wow wow wow! Fantastic, incredible, unbelievable! Worth every penny. Don't think, just buy!", "fake"),
        ("Best product ever!!! Absolutely amazing!!! Changed my life completely. Everyone should buy this right now. 100% recommended!!!", "fake"),
        ("This product deserves more than 5 stars. I can't explain how amazing it is. Totally exceeded all expectations.", "fake"),
        # --- FAKE: vague, extreme, promotional (original set) ---
        ("This product is absolutely amazing! Best purchase ever!!!", "fake"),
        ("INCREDIBLE RESULTS WOW WOW WOW best ever!!!", "fake"),
        ("Totally love this, changed my life, everyone should buy!!!", "fake"),
        ("BEST PRODUCT IN THE WORLD. 10/10 recommend to all friends!", "fake"),
        ("Exceeded all expectations! Perfect in every single way!", "fake"),
        ("Mind blowing quality!! I have never seen anything this good ever in my life!!!", "fake"),
        ("OUTSTANDING!! My whole family loves it, we bought 5 more immediately!!!", "fake"),
        ("Perfect product!! Zero complaints!! Will definitely buy again and again!!!", "fake"),
        ("Just WOW. This changed everything for me. Highly recommend to absolutely everyone.", "fake"),
        ("Best seller for a reason! No complaints at all! Pure perfection at this price!", "fake"),
        ("Amazing quality, fast shipping, great seller, love it love it love it!!!", "fake"),
        ("100% genuine product. Superb quality. Must buy for everyone. No issues at all!", "fake"),
    ]
    df = pd.DataFrame(records, columns=["review_text", "label"])
    df["label_enc"] = df["label"].map(LABEL_MAP)
    X = df[["review_text"]]
    y = df["label_enc"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    return X_train, X_test, y_train, y_test
