#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
SENTIMENT INTELLIGENCE | Samsung Customer Review NLP
Streamlit application built around the notebook's saved Random Forest + TF-IDF assets.

Run:
    streamlit run sentiment_intelligence_app.py

Keep the model/data assets in the same directory as this file.
"""
from __future__ import annotations

import re
import sys
import warnings
from pathlib import Path
from collections import Counter

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

warnings.filterwarnings("ignore", category=FutureWarning)
plt.rcParams.update({
    "figure.facecolor": "#0b1729",
    "axes.facecolor": "#12243d",
    "savefig.facecolor": "#0b1729",
    "text.color": "#edf4ff",
    "axes.labelcolor": "#d9e7fa",
    "xtick.color": "#e7f0ff",
    "ytick.color": "#e7f0ff",
    "font.size": 10,
})

# ---------------------------------------------------------------------
# PAGE CONFIG + THEME
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="Sentiment Intelligence | Review Analytics",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "P728-Dataset.xlsx"
MODEL_FILE = BASE_DIR / "rf_model.pkl"
VECTORIZER_FILE = BASE_DIR / "tfidf_vectorizer.pkl"
METADATA_FILE = BASE_DIR / "metadata.pkl"
FEATURE_FILE = BASE_DIR / "feature_columns.pkl"

SENTIMENTS = ["negative", "neutral", "positive"]
SENTIMENT_STYLE = {
    "negative": {"emoji": "😞", "color": "#ff6b7a", "label": "Negative"},
    "neutral": {"emoji": "😐", "color": "#f7c66a", "label": "Neutral"},
    "positive": {"emoji": "😊", "color": "#42d6a4", "label": "Positive"},
}

st.markdown(
    """
    <style>
    .stApp {
      background:
        radial-gradient(circle at 88% 4%, rgba(120,92,255,.16), transparent 27%),
        radial-gradient(circle at 5% 70%, rgba(0,205,190,.10), transparent 30%),
        linear-gradient(145deg,#071321 0%,#101d35 48%,#0a1428 100%);
      color:#edf4ff;
    }
    [data-testid="stSidebar"] {
      background:linear-gradient(180deg,#07101e,#101c34 65%,#0a2031);
      border-right:1px solid rgba(112,165,255,.24);
    }
    [data-testid="stSidebar"] * {color:#eaf2ff !important;}
    .block-container {max-width:1500px;padding-top:1.7rem;padding-bottom:3rem;}
    h1,h2,h3 {color:#f7f9ff !important;font-weight:820 !important;}
    p,li,label {color:#c8d6e9;}
    .hero {
      padding:1.45rem 1.7rem;border:1px solid rgba(131,164,255,.28);
      border-radius:22px;background:linear-gradient(120deg,rgba(28,47,87,.96),rgba(12,31,55,.92));
      box-shadow:0 18px 48px rgba(0,0,0,.26);margin-bottom:1.25rem;
    }
    .hero-kicker {color:#75e7dc;font-size:.76rem;font-weight:850;letter-spacing:2px;}
    .hero-copy {color:#c2d1e5;font-size:1rem;margin-bottom:0;}
    .glass {
      padding:1rem 1.15rem;border:1px solid rgba(132,164,255,.22);
      border-radius:17px;background:linear-gradient(145deg,rgba(25,48,82,.82),rgba(12,28,50,.92));
      box-shadow:0 10px 28px rgba(0,0,0,.18);margin-bottom:.6rem;
    }
    [data-testid="stMetric"] {
      background:linear-gradient(145deg,rgba(26,51,86,.96),rgba(12,29,52,.98));
      border:1px solid rgba(130,168,255,.22);border-radius:17px;
      padding:16px;min-height:112px;box-shadow:0 10px 28px rgba(0,0,0,.20);
    }
    [data-testid="stMetricLabel"] {color:#a9c5e2 !important;font-weight:750 !important;}
    [data-testid="stMetricValue"] {color:#fff !important;font-weight:850 !important;}
    .stButton>button,.stDownloadButton>button {
      border:1px solid rgba(125,218,255,.42);border-radius:12px;
      min-height:45px;font-weight:800;color:white;
      background:linear-gradient(130deg,#168bc5,#6258d9);
    }
    .stButton>button:hover,.stDownloadButton>button:hover {
      border-color:#9ceeff;background:linear-gradient(130deg,#16b6d4,#7669f4);
    }
    div[data-baseweb="select"]>div,div[data-baseweb="input"]>div,
    [data-testid="stTextArea"] textarea {
      background:#102b49 !important;border-color:rgba(125,180,245,.34) !important;
      border-radius:11px;color:white !important;
    }
    input,textarea {color:white !important;}
    [data-testid="stDataFrame"],[data-testid="stPlotlyChart"],[data-testid="stVegaLiteChart"] {
      border:1px solid rgba(132,164,255,.24);border-radius:14px;overflow:hidden;
    }
    [data-testid="stDataFrame"] {background:rgba(14,31,53,.72);}
    [data-testid="stAlert"] {border-radius:13px;}
    [data-testid="stSubheader"] {letter-spacing:.1px;}
    .stCaption {color:#9db4ce !important;}
    div[data-testid="stMetric"] [data-testid="stMetricDelta"] {font-weight:700;}
    .result-title {font-size:1.55rem;font-weight:850;color:#fff;margin:.1rem 0 .35rem;}
    .muted {color:#9db4ce;font-size:.9rem;}
    .footer {text-align:center;color:#7993b2;font-size:.78rem;padding:2rem 0 .4rem;}
    hr {border-color:rgba(132,164,255,.2);}
    @media(max-width:800px){.block-container{padding-left:1rem;padding-right:1rem;}}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------
# NOTEBOOK PREPROCESSOR
# IMPORTANT: The persisted TF-IDF vectorizer serializes this callable as
# __main__.data_clean. Keep this function name and behavior compatible.
# ---------------------------------------------------------------------
_NLP = None

def data_clean(text):
    """Notebook-compatible spaCy cleaner; keep negation words."""
    global _NLP
    text = str(text)
    text = " ".join(re.findall(r"\w+", text))
    if _NLP is None:
        import spacy
        try:
            _NLP = spacy.load("en_core_web_sm")
        except OSError as exc:
            raise RuntimeError(
                "The spaCy English model is missing. Install the project "
                "requirements (including en_core_web_sm) and restart the app."
            ) from exc
    doc = _NLP(text)
    # IMPORTANT: preserve the original notebook's Boolean expression exactly.
    # The saved TF-IDF vocabulary was fitted with this analyzer; changing its
    # filtering semantics can silently change predictions.
    return [
        token.lemma_.lower()
        for token in doc
        if not token.is_stop or token.lower_ in {
            "no", "not", "nor", "never", "n't"
        } and not token.is_punct and not token.is_digit and not token.is_bracket and not token.is_currency
    ]


# ---------------------------------------------------------------------
# LOAD DATA + TRAINED ARTIFACTS
# ---------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the trained Random Forest model...")
def load_model_assets():
    global _NLP
    import spacy
    try:
        _NLP = spacy.load("en_core_web_sm")
    except OSError as exc:
        raise RuntimeError(
            "spaCy model 'en_core_web_sm' is not installed. Run "
            "`pip install -r requirements.txt` and restart Streamlit."
        ) from exc

    required = [DATA_FILE, MODEL_FILE, VECTORIZER_FILE, METADATA_FILE]
    missing = [p.name for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing required project files: " + ", ".join(missing))

    dataset = pd.read_excel(DATA_FILE)
    dataset.columns = [str(c).strip().lower() for c in dataset.columns]
    needed = {"title", "rating", "body"}
    if not needed.issubset(dataset.columns):
        raise ValueError("Dataset must contain title, rating and body columns.")

    dataset["rating"] = pd.to_numeric(dataset["rating"], errors="coerce")
    dataset["title"] = dataset["title"].fillna("").astype(str).str.strip()
    dataset["body"] = dataset["body"].fillna("").astype(str).str.strip()
    dataset = dataset.dropna(subset=["rating"])
    dataset = dataset[dataset["body"].str.len() > 0].copy()
    dataset["Sentiment"] = np.select(
        [dataset["rating"] < 3, dataset["rating"] == 3, dataset["rating"] > 3],
        ["negative", "neutral", "positive"],
        default="neutral",
    )

    # The notebook pickled its custom analyzer as __main__.data_clean.
    # Register the compatible function on __main__ before deserializing it;
    # this is important when Streamlit executes the script through its runner.
    setattr(sys.modules["__main__"], "data_clean", data_clean)

    model = joblib.load(MODEL_FILE)
    vectorizer = joblib.load(VECTORIZER_FILE)
    metadata = joblib.load(METADATA_FILE)
    features = joblib.load(FEATURE_FILE) if FEATURE_FILE.exists() else None
    return dataset.reset_index(drop=True), model, vectorizer, metadata, features


def evaluate_saved_model(dataset, model, vectorizer):
    """Recreate the notebook's stratified 80/20 holdout for transparent metrics."""
    X = dataset[["body"]]
    y = dataset["Sentiment"]
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_test_tfidf = vectorizer.transform(X_test["body"].astype(str))
    predictions = model.predict(X_test_tfidf)
    metrics = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, average="weighted", zero_division=0),
        "Recall": recall_score(y_test, predictions, average="weighted", zero_division=0),
        "F1-Score": f1_score(y_test, predictions, average="weighted", zero_division=0),
        "Macro F1": f1_score(y_test, predictions, average="macro", zero_division=0),
    }
    return y_test.reset_index(drop=True), np.asarray(predictions), metrics


def predict_review(review, model, vectorizer):
    cleaned = str(review).strip()
    if not cleaned:
        raise ValueError("Enter a review before predicting.")
    features = vectorizer.transform([cleaned])
    probabilities = model.predict_proba(features)[0]
    classes = [str(c).lower() for c in model.classes_]
    probability_map = {label: float(probabilities[i]) for i, label in enumerate(classes)}
    # Ensure the interface always shows all three notebook sentiment classes.
    for label in SENTIMENTS:
        probability_map.setdefault(label, 0.0)
    winner = max(probability_map, key=probability_map.get)
    return winner, probability_map


def chart_style(ax):
    """Apply the app's high-contrast dark chart theme to every axis."""
    fig = ax.figure
    fig.patch.set_facecolor("#0b1729")
    ax.set_facecolor("#12243d")
    ax.tick_params(axis="both", colors="#e7f0ff", labelsize=10, length=4, width=0.8)
    ax.xaxis.label.set_color("#d9e7fa")
    ax.yaxis.label.set_color("#d9e7fa")
    ax.xaxis.label.set_fontweight("bold")
    ax.yaxis.label.set_fontweight("bold")
    ax.title.set_color("#ffffff")
    ax.title.set_fontweight("bold")
    ax.title.set_fontsize(12)
    for spine in ax.spines.values():
        spine.set_color("#49617f")
    ax.grid(axis="y", color="#7890ad", alpha=0.22, linestyle="--", linewidth=0.7)
    ax.set_axisbelow(True)
    # Keep tick labels readable even when a chart library resets their colour.
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_color("#e7f0ff")
        label.set_fontsize(9)


def show_footer():
    st.markdown(
        '<div class="footer">💬 Sentiment Intelligence &nbsp;•&nbsp; '
        'Samsung Customer Review Analytics &nbsp;•&nbsp; '
        'TF-IDF + Random Forest Classifier</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------
# INITIALIZATION
# ---------------------------------------------------------------------
try:
    with st.spinner("Preparing review data and loading the trained sentiment engine..."):
        df, model, tfidf, metadata, feature_columns = load_model_assets()
        y_test, y_pred, evaluation = evaluate_saved_model(df, model, tfidf)
except Exception as exc:
    st.error(f"Application initialization failed: {exc}")
    st.info(
        "Check that P728-Dataset.xlsx, rf_model.pkl, tfidf_vectorizer.pkl and metadata.pkl "
        "are beside this app. Install requirements.txt and the spaCy model with "
        "python -m spacy download en_core_web_sm. For pickle compatibility, use "
        "scikit-learn 1.6.1, which is the version recorded in the supplied artifacts."
    )
    st.stop()

rating_counts = df["rating"].value_counts().sort_index()
sentiment_counts = df["Sentiment"].value_counts().reindex(SENTIMENTS, fill_value=0)
cm = confusion_matrix(y_test, y_pred, labels=SENTIMENTS)
comparison = pd.DataFrame(
    [
        ["Random Forest Classifier", 0.7916667, 0.8302842, 0.7916667, 0.7454279],
        ["XGBoost Classifier", 0.7569444, 0.7130555, 0.7569444, 0.7174863],
        ["Gradient Boosting Classifier", 0.7569444, 0.7127960, 0.7569444, 0.7066961],
        ["Decision Tree Classifier", 0.6458333, 0.6361190, 0.6458333, 0.6374362],
        ["RNN", 0.4618056, 0.2132644, 0.4618056, 0.2917821],
        ["LSTM", 0.4618056, 0.2132644, 0.4618056, 0.2917821],
    ],
    columns=["Model", "Accuracy", "Precision", "Recall", "F1-Score"],
).sort_values("F1-Score", ascending=False)

# ---------------------------------------------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------------------------------------------
st.sidebar.markdown("## 💬 Sentiment AI")
st.sidebar.caption("NLP • CUSTOMER VOICE • REVIEW INTELLIGENCE")
st.sidebar.divider()

pages = [
    "📌 Dashboard Overview",
    "🔎 Exploratory Analytics",
    "💡 Sentiment Insights",
    "🤖 Model Performance",
    "✍️ Review Predictor",
    "🗂️ Dataset Explorer",
    "🧾 Prediction History",
]
page = st.sidebar.radio("🧭 Navigation", pages)

st.sidebar.divider()
st.sidebar.subheader("🟢 Platform Status")
st.sidebar.success("Review dataset ready")
st.sidebar.success("Random Forest model loaded")
st.sidebar.caption(f"📚 {len(df):,} valid customer reviews")
st.sidebar.caption(f"🧠 {getattr(model, 'n_features_in_', 0):,} TF-IDF input features")
with st.sidebar.expander("⚙️ Model configuration"):
    st.write("**Selected model:** Random Forest Classifier")
    st.write("**Vectorizer:** TF-IDF with notebook spaCy analyzer")
    st.write(f"**Trees in saved model:** {getattr(model, 'n_estimators', 'N/A')}")
    st.write(f"**Maximum depth:** {getattr(model, 'max_depth', 'N/A')}")
    st.write(f"**Minimum split / leaf:** {getattr(model, 'min_samples_split', 'N/A')} / {getattr(model, 'min_samples_leaf', 'N/A')}")
    st.write(f"**Class weighting:** {getattr(model, 'class_weight', 'N/A')}")
    st.write("**Output:** Negative / Neutral / Positive")
with st.sidebar.expander("📦 Dataset summary"):
    st.metric("Reviews", f"{len(df):,}")
    st.metric("Average rating", f"{df['rating'].mean():.2f} / 5")
    st.metric("Unique ratings", f"{df['rating'].nunique()}")

# ---------------------------------------------------------------------
# HERO
# ---------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <div class="hero-kicker">CUSTOMER EXPERIENCE • NATURAL LANGUAGE INTELLIGENCE</div>
      <h1>💬 Sentiment Intelligence Studio</h1>
      <p class="hero-copy">Turn customer reviews into actionable insight. Explore the Samsung review
      dataset, understand model performance, and classify any review with transparent
      positive, neutral and negative probability scores.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------
# DASHBOARD
# ---------------------------------------------------------------------
if page == "📌 Dashboard Overview":
    st.header("📊 Customer Review Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("📝 Total reviews", f"{len(df):,}")
    c2.metric("⭐ Average rating", f"{df['rating'].mean():.2f} / 5")
    c3.metric("😊 Positive reviews", f"{sentiment_counts['positive']:,}")
    c4.metric("🎯 Holdout accuracy", f"{evaluation['Accuracy']:.2%}")

    left, right = st.columns(2)
    with left:
        st.subheader("⭐ Rating Distribution")
        fig, ax = plt.subplots(figsize=(8.4, 4.6), constrained_layout=True)
        rating_counts.plot(kind="bar", ax=ax)
        ax.set_xlabel("Customer rating")
        ax.set_ylabel("Number of reviews")
        ax.set_title("Review Count by Rating")
        chart_style(ax)
        plt.xticks(rotation=0)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    with right:
        st.subheader("💬 Rating-derived Sentiment Mix")
        fig, ax = plt.subplots(figsize=(8.4, 4.6), constrained_layout=True)
        values = [sentiment_counts[x] for x in SENTIMENTS]
        bars = ax.bar(
            ["Negative 😞", "Neutral 😐", "Positive 😊"],
            values,
        )
        ax.set_ylabel("Number of reviews")
        ax.set_title("Sentiment Distribution")
        chart_style(ax)
        ax.bar_label(bars, padding=3, color="white", fontweight="bold")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.subheader("🧠 Model Snapshot")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{evaluation['Accuracy']:.2%}")
    m2.metric("Precision", f"{evaluation['Precision']:.2%}")
    m3.metric("Recall", f"{evaluation['Recall']:.2%}")
    m4.metric("Weighted F1", f"{evaluation['F1-Score']:.2%}")
    st.info(
        "Sentiment labels in the supplied supervised dataset are derived from ratings: "
        "1–2 = Negative, 3 = Neutral, and 4–5 = Positive."
    )
    st.subheader("🔍 Recent Customer Reviews")
    preview = df[["title", "rating", "Sentiment", "body"]].tail(10).iloc[::-1]
    st.dataframe(preview, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------
# EXPLORATORY ANALYTICS
# ---------------------------------------------------------------------
elif page == "🔎 Exploratory Analytics":
    st.header("🔎 Exploratory Data Analysis")
    st.caption("Dataset structure, rating patterns, text lengths and frequently used review terms.")
    a, b, c, d = st.columns(4)
    a.metric("Missing values", f"{int(df.isna().sum().sum()):,}")
    b.metric("Duplicate rows", f"{int(df.duplicated().sum()):,}")
    c.metric("Text features", f"{len(tfidf.get_feature_names_out()):,}")
    d.metric("Average review length", f"{df['body'].str.split().str.len().mean():.1f} words")

    left, right = st.columns(2)
    with left:
        st.subheader("📏 Review Length Distribution")
        lengths = df["body"].str.split().str.len()
        fig, ax = plt.subplots(figsize=(8.4, 4.6), constrained_layout=True)
        ax.hist(lengths, bins=25)
        ax.set_xlabel("Words per review")
        ax.set_ylabel("Frequency")
        ax.set_title("Customer Review Length")
        chart_style(ax)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    with right:
        st.subheader("⭐ Rating vs. Review Length")
        temp = df.assign(Review_Words=lengths)
        fig, ax = plt.subplots(figsize=(8.4, 4.6), constrained_layout=True)
        sns.boxplot(data=temp, x="rating", y="Review_Words", ax=ax)
        ax.set_xlabel("Rating")
        ax.set_ylabel("Words per review")
        ax.set_title("Review Length by Rating")
        chart_style(ax)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.subheader("🧩 Most Frequent Review Terms")
    terms = Counter(
        word.lower()
        for text in df["body"].astype(str)
        for word in re.findall(r"[A-Za-z][A-Za-z']+", text)
        if len(word) > 2
    )
    common = pd.DataFrame(terms.most_common(20), columns=["Term", "Frequency"])
    fig, ax = plt.subplots(figsize=(11, 5.6), constrained_layout=True)
    sns.barplot(data=common, x="Frequency", y="Term", ax=ax)
    ax.set_title("Top 20 Raw Review Terms")
    chart_style(ax)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.subheader("📚 Descriptive Statistics")
    st.dataframe(df[["rating"]].describe().T, use_container_width=True)

# ---------------------------------------------------------------------
# SENTIMENT INSIGHTS
# ---------------------------------------------------------------------
elif page == "💡 Sentiment Insights":
    st.header("💡 Sentiment & Customer Voice Insights")
    st.markdown(
        """
        The notebook creates supervised sentiment labels from customer star ratings:
        - **Negative 😞:** rating below 3 (1–2 stars)
        - **Neutral 😐:** rating equal to 3
        - **Positive 😊:** rating above 3 (4–5 stars)
        """
    )
    left, right = st.columns(2)
    with left:
        st.subheader("📊 Sentiment Share")
        share = (sentiment_counts / sentiment_counts.sum() * 100).rename("Share (%)")
        st.dataframe(
            pd.DataFrame({
                "Sentiment": ["Negative 😞", "Neutral 😐", "Positive 😊"],
                "Reviews": [sentiment_counts[s] for s in SENTIMENTS],
                "Share (%)": [share[s] for s in SENTIMENTS],
            }).round(2),
            use_container_width=True,
            hide_index=True,
        )
    with right:
        st.subheader("⭐ Rating Rule")
        st.markdown(
            """
            <div class="glass">
              <div style="font-size:1.05rem;font-weight:800">1–2 stars → Negative 😞</div>
              <div style="font-size:1.05rem;font-weight:800">3 stars → Neutral 😐</div>
              <div style="font-size:1.05rem;font-weight:800">4–5 stars → Positive 😊</div>
              <p class="muted">This is the notebook's target-label rule, not a live rating inferred from review text.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("🧪 Lexicon-Based NLP Tools in the Notebook")
    st.markdown(
        """
        | Tool | Notebook interpretation |
        |---|---|
        | TextBlob | Polarity ranges from -1 to +1; values below 0 are negative, near 0 neutral, above 0 positive. |
        | VADER | Compound score is used; below -0.05 negative, between -0.05 and +0.05 neutral, above +0.05 positive. |
        """
    )
    st.caption(
        "The deployed predictor uses the saved TF-IDF + Random Forest classifier. "
        "TextBlob/VADER are described as notebook analysis tools and are not substituted "
        "for the trained classifier's probability outputs."
    )

    st.subheader("📝 Sample Customer Feedback")
    sample = df.sample(min(8, len(df)), random_state=42)[["rating", "Sentiment", "body"]]
    st.dataframe(sample, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------
# MODEL PERFORMANCE
# ---------------------------------------------------------------------
elif page == "🤖 Model Performance":
    st.header("🤖 Selected Model & Evaluation")
    st.caption("Live metrics below are recomputed from the packaged Random Forest model. The comparison table later on this page shows the separate benchmark values recorded in the project notebook.")
    a, b, c, d = st.columns(4)
    a.metric("Accuracy", f"{evaluation['Accuracy']:.2%}")
    b.metric("Precision", f"{evaluation['Precision']:.2%}")
    c.metric("Recall", f"{evaluation['Recall']:.2%}")
    d.metric("Weighted F1", f"{evaluation['F1-Score']:.2%}")
    st.metric("Macro F1", f"{evaluation['Macro F1']:.2%}", help="Unweighted average of the three class F1-scores; useful when class sizes differ.")

    st.subheader("🏁 Notebook Model Comparison")
    st.dataframe(
        comparison.style.format({
            "Accuracy": "{:.2%}", "Precision": "{:.2%}",
            "Recall": "{:.2%}", "F1-Score": "{:.2%}"
        }),
        use_container_width=True,
        hide_index=True,
    )
    st.subheader("📈 Benchmark Comparison — Accuracy vs Weighted F1")
    fig, ax = plt.subplots(figsize=(11.5, 5.2), constrained_layout=True)
    positions = np.arange(len(comparison))
    width = 0.36
    bars_a = ax.bar(positions - width / 2, comparison["Accuracy"], width,
                    label="Accuracy", color="#36b8e8", edgecolor="#d8f4ff", linewidth=0.5)
    bars_f = ax.bar(positions + width / 2, comparison["F1-Score"], width,
                    label="Weighted F1", color="#9b8cff", edgecolor="#eeeaff", linewidth=0.5)
    ax.set_xticks(positions)
    ax.set_xticklabels(comparison["Model"], rotation=18, ha="right")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score (0–1)")
    ax.set_title("Reported Notebook Model Results")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
    ax.bar_label(bars_a, labels=[f"{v:.1%}" for v in comparison["Accuracy"]], padding=3,
                 color="#f4f8ff", fontsize=8, fontweight="bold")
    ax.bar_label(bars_f, labels=[f"{v:.1%}" for v in comparison["F1-Score"]], padding=3,
                 color="#f4f8ff", fontsize=8, fontweight="bold")
    ax.legend(facecolor="#1b3150", edgecolor="#49617f", labelcolor="#f4f8ff")
    chart_style(ax)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    left, right = st.columns(2)
    with left:
        st.subheader("🧮 Confusion Matrix")
        fig, ax = plt.subplots(figsize=(6.4, 5.4), constrained_layout=True)
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="mako", cbar=False, annot_kws={"color": "white", "fontsize": 12, "fontweight": "bold"},
            xticklabels=["Negative", "Neutral", "Positive"],
            yticklabels=["Negative", "Neutral", "Positive"], ax=ax,
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title("Random Forest — Holdout Confusion Matrix")
        chart_style(ax)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    with right:
        st.subheader("🌲 Top Feature Importance")
        try:
            names = np.asarray(tfidf.get_feature_names_out())
            importance = np.asarray(model.feature_importances_)
            top_idx = np.argsort(importance)[-20:][::-1]
            top_features = pd.DataFrame({
                "Feature": names[top_idx],
                "Importance": importance[top_idx],
            })
            fig, ax = plt.subplots(figsize=(7.4, 5.4), constrained_layout=True)
            sns.barplot(data=top_features, x="Importance", y="Feature", ax=ax)
            ax.set_title("Top 20 TF-IDF Feature Importances")
            chart_style(ax)
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        except Exception as exc:
            st.info(f"Feature importance is unavailable for this artifact: {exc}")

    st.subheader("😐 Neutral-Class Health Check")
    neutral_report = classification_report(
        y_test, y_pred, labels=SENTIMENTS, output_dict=True, zero_division=0
    )["neutral"]
    n1, n2, n3 = st.columns(3)
    n1.metric("Neutral precision", f"{neutral_report['precision']:.2%}")
    n2.metric("Neutral recall", f"{neutral_report['recall']:.2%}")
    n3.metric("Neutral F1-score", f"{neutral_report['f1-score']:.2%}")
    st.caption("These are measured on the held-out test split. No rule or probability boost is applied to force neutral predictions.")

    st.subheader("📋 Detailed Classification Report")
    report = classification_report(
        y_test, y_pred, labels=SENTIMENTS, output_dict=True, zero_division=0
    )
    report_df = pd.DataFrame(report).T
    st.dataframe(report_df.round(4), use_container_width=True)

    st.info(
        "The benchmark table reproduces the notebook's recorded model results. "
        "The headline metrics, class-wise report and confusion matrix are recalculated "
        "from the packaged Random Forest artifact on the current stratified holdout split. "
        "Small differences can occur across scikit-learn versions; use the same version "
        "used to create the pickle artifacts for reproducible results."
    )

# ---------------------------------------------------------------------
# LIVE REVIEW PREDICTOR
# ---------------------------------------------------------------------
elif page == "✍️ Review Predictor":
    st.header("✍️ Live Customer Review Sentiment")
    st.write(
        "Paste a customer review and run the trained Random Forest classifier. "
        "The app displays the predicted class and the model's class probabilities."
    )
    example_reviews = {
        "Positive example 😊": "The phone is amazing, the battery lasts all day and the camera quality is excellent.",
        "Neutral example 😐": "The phone is okay. The display is average and the battery is acceptable.",
        "Negative example 😞": "Very disappointed with this phone. The battery drains quickly and the camera quality is poor.",
    }
    chosen_example = st.selectbox("💡 Try a sample review", ["Write my own review"] + list(example_reviews))
    default_text = "" if chosen_example == "Write my own review" else example_reviews[chosen_example]
    review = st.text_area(
        "📝 Enter customer review",
        value=default_text,
        height=170,
        placeholder="Example: The phone has excellent battery life and camera quality...",
        help="The review body is passed through the same saved TF-IDF preprocessing pipeline used during model training.",
    )
    count = len(review.strip().split())
    st.caption(f"✍️ {count} words • {len(review)} characters")

    if st.button("🚀 Predict Sentiment", type="primary", use_container_width=True):
        if not review.strip():
            st.warning("Please enter a review before clicking Predict Sentiment.")
        else:
            try:
                with st.spinner("Analyzing review with the trained Random Forest model..."):
                    predicted, probs = predict_review(review, model, tfidf)
                style = SENTIMENT_STYLE[predicted]
                st.markdown("---")
                st.markdown(
                    f'<div class="glass"><div class="muted">PREDICTED CUSTOMER SENTIMENT</div>'
                    f'<div class="result-title">{style["emoji"]} {style["label"]}</div>'
                    f'<div class="muted">Highest model probability: {probs[predicted]:.2%}</div></div>',
                    unsafe_allow_html=True,
                )
                st.subheader("📊 Sentiment Probability Breakdown")
                cols = st.columns(3)
                for col, label in zip(cols, SENTIMENTS):
                    info = SENTIMENT_STYLE[label]
                    col.metric(f"{info['emoji']} {info['label']}", f"{probs[label] * 100:.2f}%")
                    col.progress(float(np.clip(probs[label], 0, 1)))
                prob_frame = pd.DataFrame({
                    "Sentiment": ["Negative 😞", "Neutral 😐", "Positive 😊"],
                    "Probability (%)": [probs["negative"] * 100, probs["neutral"] * 100, probs["positive"] * 100],
                })
                fig, ax = plt.subplots(figsize=(8.8, 3.8), constrained_layout=True)
                probability_bars = ax.barh(
                    prob_frame["Sentiment"], prob_frame["Probability (%)"],
                    color=[SENTIMENT_STYLE[s]["color"] for s in SENTIMENTS],
                    edgecolor="#e8f2ff", linewidth=0.7, height=0.56
                )
                ax.set_xlim(0, 108)
                ax.set_xlabel("Model probability (%)")
                ax.set_title("Class probability distribution")
                ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0f}%"))
                ax.bar_label(probability_bars,
                             labels=[f"{v:.2f}%" for v in prob_frame["Probability (%)"]],
                             padding=5, color="#ffffff", fontsize=10, fontweight="bold")
                ax.grid(axis="x", color="#7890ad", alpha=0.22, linestyle="--")
                chart_style(ax)
                fig.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
                st.caption(
                    "Values are the saved Random Forest model's predict_proba outputs. "
                    "They are model probability estimates, not calibrated guarantees of correctness."
                )
                history_row = {
                    "Review": review.strip(),
                    "Predicted Sentiment": predicted,
                    "Negative (%)": round(probs["negative"] * 100, 2),
                    "Neutral (%)": round(probs["neutral"] * 100, 2),
                    "Positive (%)": round(probs["positive"] * 100, 2),
                }
                if "prediction_history" not in st.session_state:
                    st.session_state.prediction_history = []
                st.session_state.prediction_history.insert(0, history_row)
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")

    st.markdown("---")
    st.subheader("⚡ How this prediction works")
    st.markdown(
        """
        1. The review text is cleaned using the notebook's spaCy analyzer.
        2. The saved TF-IDF vectorizer converts the text into the model's feature space.
        3. The selected Random Forest classifier returns probabilities for its three learned classes.
        4. The class with the highest probability is displayed as the predicted sentiment.
        """
    )

# ---------------------------------------------------------------------
# DATASET EXPLORER
# ---------------------------------------------------------------------
elif page == "🗂️ Dataset Explorer":
    st.header("🗂️ Historical Review Dataset Explorer")
    left, right = st.columns(2)
    with left:
        rating_filter = st.multiselect(
            "⭐ Filter by rating",
            options=sorted(df["rating"].dropna().unique().tolist()),
            default=sorted(df["rating"].dropna().unique().tolist()),
        )
    with right:
        sentiment_filter = st.multiselect(
            "💬 Filter by sentiment",
            options=SENTIMENTS,
            default=SENTIMENTS,
        )
    filtered = df[
        df["rating"].isin(rating_filter) & df["Sentiment"].isin(sentiment_filter)
    ].copy()
    x, y, z = st.columns(3)
    x.metric("🔎 Matching reviews", f"{len(filtered):,}")
    y.metric("⭐ Average rating", f"{filtered['rating'].mean():.2f}" if len(filtered) else "N/A")
    z.metric("💬 Sentiment classes", f"{filtered['Sentiment'].nunique()}")
    st.dataframe(filtered, use_container_width=True, height=480, hide_index=True)
    st.download_button(
        "⬇️ Download filtered reviews (CSV)",
        filtered.to_csv(index=False).encode("utf-8"),
        "sentiment_filtered_reviews.csv",
        "text/csv",
        use_container_width=True,
    )
    st.subheader("📚 Dataset Schema")
    schema = pd.DataFrame({
        "Column": df.columns,
        "Data type": [str(df[c].dtype) for c in df.columns],
        "Available values": [int(df[c].notna().sum()) for c in df.columns],
    })
    st.dataframe(schema, use_container_width=True, hide_index=True)
    st.download_button(
        "⬇️ Download cleaned dataset (CSV)",
        df.to_csv(index=False).encode("utf-8"),
        "sentiment_cleaned_dataset.csv",
    )

# ---------------------------------------------------------------------
# PREDICTION HISTORY
# ---------------------------------------------------------------------
elif page == "🧾 Prediction History":
    st.header("🧾 Your Prediction Session")
    history = st.session_state.get("prediction_history", [])
    if not history:
        st.info("No reviews have been predicted in this session yet. Open Review Predictor to analyze a review.")
    else:
        history_df = pd.DataFrame(history)
        st.metric("🔢 Reviews analyzed this session", len(history_df))
        st.dataframe(history_df, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Export prediction history",
            history_df.to_csv(index=False).encode("utf-8"),
            "sentiment_prediction_history.csv",
            "text/csv",
        )
        if st.button("🗑️ Clear session history"):
            st.session_state.prediction_history = []
            st.rerun()

show_footer()
