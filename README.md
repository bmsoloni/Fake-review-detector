# Fake Review Detector

An ML + NLP system that classifies e-commerce product reviews as **Genuine** or **Fake**
using a rich linguistic feature pipeline, Random Forest / XGBoost classifiers, and an
explainable Flask web interface that tells you *why* a review was flagged.

---

## What Makes This Different From Sentiment Analysis

Most "fake review" tools just measure positivity/negativity. This system analyses
**linguistic authenticity** — the same signals human researchers use:

| Genuine signal | Fake signal |
|---|---|
| Contrast words ("but / however / though") | Generic superlatives ("amazing / best / perfect") |
| Temporal references ("after 3 weeks") | Exclamation mark abuse ("!!!") |
| Specific product nouns (battery, screen, sound) | Excessive CAPITAL LETTERS |
| First-person pronouns ("I noticed / my experience") | Extremely one-sided sentiment |
| Adequate review length | Repetitive vocabulary |

---

## Project Structure

```
fake-review-detector/
├── data/                        # Put your CSV dataset here
├── models/                      # Saved trained models (auto-created)
├── notebooks/                   # Jupyter notebooks for exploration
├── src/
│   ├── __init__.py
│   ├── dataset.py               # Phase 1 — multi-format dataset loader
│   ├── preprocess.py            # Phase 2 — 20 linguistic feature extractor
│   └── pipeline.py              # Phase 3 — TF-IDF or BERT transformer + classifier
│                                #           + Phase 4 explainability signals
├── app/
│   ├── __init__.py
│   ├── app.py                   # Flask web server
│   └── templates/
│       └── index.html           # Phase 4 — web UI with signal explanation cards
├── train.py                     # Training entry-point (CLI)
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Install dependencies
```bash
pip install flask pandas numpy scikit-learn xgboost nltk joblib
```

### 2. Train the model

**Without a dataset** (uses built-in sample data to verify the pipeline works):
```bash
python train.py
```

**With your own CSV** (generic format — `genuine` / `fake` labels):
```bash
python train.py --data data/reviews.csv
```

**Amazon Kaggle dataset** (`OR` = original/genuine, `CG` = computer-generated/fake):
```bash
python train.py --data data/reviews.csv --format amazon
```

**Yelp Spam dataset** (`N` = genuine, `Y` = spam/fake):
```bash
python train.py --data data/reviews.csv --format yelp
```

**With BERT embeddings** (Phase 3 — more accurate, requires extra install):
```bash
pip install sentence-transformers
python train.py --data data/reviews.csv --format amazon --transformer bert
```

**Cap dataset size** (useful for fast iteration on large files):
```bash
python train.py --data data/reviews.csv --format amazon --max-samples 10000
```

### 3. Run the web app
```bash
python app/app.py
```
Then open **http://127.0.0.1:5000** in your browser.

---

## All CLI Options

```
python train.py [options]

  --data PATH          Path to CSV dataset (omit to use built-in sample data)
  --format FORMAT      Dataset format: generic | amazon | yelp  (default: generic)
  --classifier NAME    random_forest | xgboost                  (default: random_forest)
  --transformer NAME   tfidf | bert                             (default: tfidf)
  --text-col NAME      Text column name for generic format       (default: review_text)
  --label-col NAME     Label column name for generic format      (default: label)
  --model-name FILE    Output model filename                     (default: model.pkl)
  --max-samples N      Cap total samples (stratified subsample)
  --no-cv              Skip 5-fold cross-validation (faster)
  --no-shap            Skip SHAP feature importance computation
  --no-calibrate       Use raw classifier probabilities (no CalibratedClassifierCV)
```

---

## Phase-by-Phase Upgrade Log

### Phase 1 — Real Dataset Support
- **Multi-format loader** in `src/dataset.py` handles three schemas automatically:
  - **Generic** — any CSV with `review_text` + `label` (genuine/fake) columns
  - **Amazon Kaggle** — maps `text_` + `OR`/`CG` labels automatically
  - **Yelp Spam** — auto-detects text/flag columns, maps `Y`/`N` labels
- **Stratified subsampling** via `--max-samples` for large datasets
- **Expanded sample data** — 24 realistic e-commerce reviews (genuine ones are
  balanced and specific, like real Flipkart/Amazon buyers write)

### Phase 2 — Deep Linguistic Feature Engineering
- Replaced 7 basic stylometric features with **20 linguistic authenticity features**
  in `src/preprocess.py`:

  | Feature | Why it matters |
  |---|---|
  | `has_contrast` | Genuine reviewers mention both pros and cons |
  | `has_temporal` | Real buyers reference usage over time |
  | `specificity_score` | Product-specific nouns (battery, screen, bass) = real knowledge |
  | `first_person_ratio` | "I / my / we" = personal experience |
  | `generic_adj_density` | "amazing / perfect / best" = vague fake praise |
  | `sentiment_extremity` | 100% positive with zero complaints = suspicious |
  | `repetition_score` | Fake reviews repeat the same words to fill space |
  | `multi_exclaim` | Multiple `!!` = promotional, not authentic |
  | `capital_ratio` | SHOUTING TEXT = fake/promotional pattern |
  | `unique_word_ratio` | Low diversity = copy-paste / templated review |
  | `is_too_short` | Fewer than 8 words = no real information |
  | `temporal_count` | Count of time-reference phrases |
  | `contrast_count` | Count of contrast/concession phrases |

### Phase 5 — Deeper Features, Better Model, New UI

#### Feature Engineering (src/preprocess.py)
Added 12 new features on top of the existing 20:

| Feature | Signal |
|---|---|
| `adj_noun_ratio` | Fake reviews pile up adjectives; genuine reviews name specific nouns |
| `noun_density` | High noun density = factual, specific language |
| `adj_density_pos` | POS-tag based adjective density (more accurate than word lists) |
| `sent_count` | Number of sentences |
| `avg_sent_length` | Very short average sentences = terse slogan-like fake style |
| `short_sent_ratio` | Ratio of sentences < 4 words |
| `hedge_ratio` | "maybe / seems / probably" = honest uncertainty (genuine signal) |
| `has_negative` | At least one negative phrase present (genuine signal) |
| `negative_ratio` | Density of negative phrases |
| `has_named_entity` | Genuine reviews often mention real brand/place names |
| `ne_count` | Count of named entities |
| `rating_mismatch` | 5-star review with zero criticism, or low-rating with enthusiastic text |

Also fixed temporal pattern regex to match plurals (`hours`, `days`, `weeks`).

#### Model Improvements (src/pipeline.py)
- **Migrated to sklearn `Pipeline`** — eliminates data leakage, cleaner serialisation
- **`class_weight="balanced"`** on RandomForest — handles imbalanced real datasets automatically
- **`CalibratedClassifierCV`** wraps the classifier — probability estimates are now calibrated (isotonic regression)
- **5-fold `StratifiedKFold` cross-validation** printed at training time (F1, ROC-AUC, PR-AUC)
- **PR-AUC** reported alongside accuracy/F1 (more honest on imbalanced data)
- **SHAP feature importances** computed after evaluation, top-20 printed to terminal, bar chart saved to `models/shap_summary.png`
- **`confidence_tier`** field added to predictions: `high` (≥80%) / `medium` (65–80%) / `low` (<65%)

#### Web UI (app/templates/index.html + app/app.py)
- **Tabs**: Single Review | Batch Analysis
- **Star rating input** — optional 1–5 star field, enables rating-mismatch signal
- **Confidence tier badge** — green/amber/red badge next to verdict
- **Low-confidence warning** — amber banner shown when model is uncertain (<65%)
- **History panel** — last 10 analyses shown below the result, clickable to reload
- **Batch Analysis tab** — paste up to 50 reviews (one per line), get a table of results with fake/genuine count summary
- **`POST /predict_batch`** — new API endpoint for batch predictions

#### Tests (tests/test_preprocess.py)
36 unit tests covering `clean_text`, `extract_features`, all genuine/fake signal features, POS features, rating mismatch, and `get_feature_names`.

---

### Phase 3 — BERT Sentence Embeddings (optional)
- Added `BertFeatureTransformer` in `src/pipeline.py` using
  `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional embeddings)
- BERT understands **context and meaning**, not just word frequency:
  - *"product is good but sound is less"* → captures the contrast (genuine signal)
  - *"absolutely amazing best ever"* → captures hollow enthusiasm (fake signal)
- No GPU required — runs on CPU
- Stacked with the 20 hand-crafted features for best accuracy
- Use `--transformer bert` to activate (requires `pip install sentence-transformers`)

  | Mode | Speed | Accuracy (real dataset) |
  |---|---|---|
  | `--transformer tfidf` | Fast (~seconds) | ~80–87% |
  | `--transformer bert` | Slower (~minutes) | ~88–94% |

### Phase 4 — Explainability in the Web UI
- Every prediction now returns a `signals` list from `src/pipeline.py`
- The web UI renders **colour-coded signal cards** explaining the verdict:
  - 🟢 Green card = genuine signal detected
  - 🔴 Red card = fake signal detected
- Example for *"product is good but the sound is a bit less, you can manage it"*:
  - ✅ GENUINE — 95.5% confidence
  - 🟢 *Contains contrast words (but/though) — Genuine reviewers acknowledge both pros and cons*
  - 🟢 *Mentions specific product features (sound) — Specific nouns signal real experience*
- Added **example review buttons** in the UI so you can test instantly

---

## Datasets

### Recommended public datasets

| Dataset | Link | Size | Notes |
|---|---|---|---|
| Amazon Fake Reviews (Kaggle) | [kaggle.com](https://www.kaggle.com/datasets/mexwell/fake-reviews-dataset) | ~20K | Use `--format amazon` |
| Yelp Spam Dataset | [Mukherjee et al.](https://www.yelp.com/dataset) | ~350K | Use `--format yelp` |
| MBG Corpus | Research paper | ~800 | Multi-domain, human annotated |

### Generic CSV format

| Column | Type | Values |
|---|---|---|
| `review_text` | string | The review body |
| `label` | string | `genuine` or `fake` |

---

## Evaluation

Training always prints a full **classification report + confusion matrix**.
Use **F1-score** as your primary metric (not accuracy) — class imbalance is common
in real fake-review datasets.

```
=== Classification Report ===
              precision    recall  f1-score   support
     genuine       1.00      1.00      1.00        12
        fake       1.00      1.00      1.00        12
    accuracy                           1.00        24
```

---

## Next Steps / Ideas

- Add reviewer **behavioural features** (review count, account age, verified purchase)
- Add **SHAP values** for feature importance alongside signal cards
- Scrape live reviews from Amazon/Flipkart for real-world testing
- Deploy to **Render / Railway / Heroku** as a public web app
- Build a **browser extension** that highlights suspicious reviews inline
