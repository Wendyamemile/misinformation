
from pathlib import Path
import html
import re
from urllib.parse import urlparse

import gradio as gr
import joblib
import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

EVIDENCE_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "evidence"
    / "final_evidence_dataset.csv"
)

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

SIMILARITY_THRESHOLD = 0.35
TOP_K = 5

LIAR_LABELS = {
    0: "Pants-fire",
    1: "False",
    2: "Barely-true",
    3: "Half-true",
    4: "Mostly-true",
    5: "True",
}

CATEGORIES = [
    "US political claims",
    "Artificial intelligence claims",
    "Climate change claims",
    "Technology claims",
    "Vaccine health claims",
]


# ============================================================
# 2. LOAD CLASSIFICATION MODELS
# ============================================================

print("Loading classification models...")

gossipcop_model = joblib.load(
    MODEL_DIR / "tfidf_logistic_regression.pkl"
)

gossipcop_vectorizer = joblib.load(
    MODEL_DIR / "tfidf_vectorizer.pkl"
)

liar_model = joblib.load(
    MODEL_DIR / "liar_logistic_regression.pkl"
)

liar_vectorizer = joblib.load(
    MODEL_DIR / "liar_tfidf_vectorizer.pkl"
)

print("Classification models loaded successfully!")


# ============================================================
# 3. LOAD FINAL EVIDENCE DATASET
# ============================================================

print("Loading evidence dataset...")

if not EVIDENCE_PATH.exists():
    raise FileNotFoundError(
        f"Evidence dataset not found: {EVIDENCE_PATH}"
    )

evidence_df = pd.read_csv(EVIDENCE_PATH)

required_columns = [
    "search_topic",
    "claim",
    "publisher",
    "rating",
    "article_url",
]

missing_columns = [
    column
    for column in required_columns
    if column not in evidence_df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing evidence columns: {missing_columns}"
    )

evidence_df = evidence_df.dropna(
    subset=["search_topic", "claim"]
).copy()

evidence_df["search_topic"] = (
    evidence_df["search_topic"]
    .astype(str)
    .str.strip()
)

evidence_df["claim"] = (
    evidence_df["claim"]
    .astype(str)
    .str.strip()
)

# Normalize category values for reliable matching.
evidence_df["normalized_topic"] = (
    evidence_df["search_topic"]
    .str.casefold()
)

print("\nEvidence records by category:")

print(
    evidence_df["search_topic"]
    .value_counts()
)


# ============================================================
# 4. CREATE EMBEDDINGS FROM THE FINAL DATASET
# ============================================================

print("\nLoading sentence embedding model...")

embedding_model = SentenceTransformer(
    EMBEDDING_MODEL_NAME
)

print("Creating evidence embeddings...")

evidence_embeddings = embedding_model.encode(
    evidence_df["claim"].tolist(),
    convert_to_numpy=True,
    show_progress_bar=True
)

print(
    "Embedding matrix shape:",
    evidence_embeddings.shape
)

print("Evidence system ready!")


# ============================================================
# 5. GENERAL HELPERS
# ============================================================

def safe_text(value):

    if pd.isna(value):
        return "Not provided"

    return html.escape(str(value))


def extract_url(value):
    """
    Extract URLs from either:
    - Plain URLs
    - Markdown links: [title](https://example.com)
    """

    if pd.isna(value):
        return None

    value = str(value).strip()

    markdown_match = re.search(
        r"\]\((https?://[^)\s]+)\)",
        value
    )

    if markdown_match:
        url = markdown_match.group(1)

    else:
        url_match = re.search(
            r"https?://[^\s<>]+",
            value
        )

        if not url_match:
            return None

        url = url_match.group(0).rstrip(".,;")

    parsed = urlparse(url)

    if parsed.scheme not in ("http", "https"):
        return None

    if not parsed.netloc:
        return None

    return url


def get_review_date(row):

    if "review_date" not in row.index:
        return "Not provided"

    value = row["review_date"]

    if pd.isna(value):
        return "Not provided"

    return safe_text(value)


# ============================================================
# 6. EVIDENCE RESULT CARD
# ============================================================

def evidence_card(row, similarity):

    claim = safe_text(row["claim"])

    publisher = safe_text(
        row.get("publisher")
    )

    rating = safe_text(
        row.get("rating")
    )

    review_date = get_review_date(row)

    url = extract_url(
        row.get("article_url")
    )

    if url:

        safe_url = html.escape(
            url,
            quote=True
        )

        link_html = f"""
        <a href="{safe_url}"
           target="_blank"
           rel="noopener noreferrer">
           Read original fact-check ↗
        </a>
        """

    else:

        link_html = """
        <span>No valid article link available</span>
        """

    return f"""
    <div class="evidence-card">

        <div class="evidence-top">

            <strong>{publisher}</strong>

            <span class="rating">
                {rating}
            </span>

        </div>

        <p class="evidence-claim">
            {claim}
        </p>

        <div class="evidence-meta">

            <span>
                Similarity: {similarity:.1%}
            </span>

            <span>
                Review date: {review_date}
            </span>

        </div>

        <div class="evidence-link">
            {link_html}
        </div>

    </div>
    """


# ============================================================
# 7. SEMANTIC EVIDENCE RETRIEVAL
# ============================================================

def search_evidence(query, category):

    if not query or not query.strip():

        return """
        <div class="notice">
            Please enter a claim to search for evidence.
        </div>
        """

    # FIX:
    # Compare category names without case sensitivity.
    normalized_category = category.strip().casefold()

    category_df = evidence_df[
        evidence_df["normalized_topic"]
        == normalized_category
    ].copy()

    print(
        f"\nSearching category: {category}"
    )

    print(
        "Records available:",
        len(category_df)
    )

    if category_df.empty:

        return f"""
        <div class="notice">
            No evidence records are available for
            {html.escape(category)}.
        </div>
        """

    # Use the original CSV row positions to select
    # the corresponding embeddings.
    row_positions = category_df.index.to_numpy()

    category_embeddings = evidence_embeddings[
        row_positions
    ]

    query_embedding = embedding_model.encode(
        [query.strip()],
        convert_to_numpy=True
    )

    similarities = cosine_similarity(
        query_embedding,
        category_embeddings
    )[0]

    sorted_positions = np.argsort(
        similarities
    )[::-1]

    matches = []

    for position in sorted_positions:

        score = float(
            similarities[position]
        )

        if score < SIMILARITY_THRESHOLD:
            continue

        row = category_df.iloc[position]

        matches.append(
            (row, score)
        )

        if len(matches) >= TOP_K:
            break

    if not matches:

        return f"""
        <div class="notice">

            <strong>No sufficiently similar evidence found.</strong>

            <p>
                The system searched the
                {html.escape(category)} collection,
                but no records met the similarity threshold
                of {SIMILARITY_THRESHOLD:.0%}.
            </p>

            <p>
                This does not establish whether the claim
                is true or false.
            </p>

        </div>
        """

    cards = "".join(
        evidence_card(row, score)
        for row, score in matches
    )

    return f"""
    <div class="results-heading">

        <h3>Matching fact-check evidence</h3>

        <p>
            {len(matches)} matching record(s) found.
        </p>

    </div>

    {cards}

    <p class="small-note">
        Similarity measures textual similarity,
        not factual accuracy.
    </p>
    """


# ============================================================
# 8. GOSSIPCOP HEADLINE CLASSIFIER
# ============================================================

def analyze_gossipcop(headline):

    if not headline or not headline.strip():

        return (
            "<div class='notice'>Please enter a headline.</div>",
            ""
        )

    vector = gossipcop_vectorizer.transform(
        [headline.strip()]
    )

    prediction = int(
        gossipcop_model.predict(vector)[0]
    )

    probabilities = gossipcop_model.predict_proba(
        vector
    )[0]

    classes = list(
        gossipcop_model.classes_
    )

    probability_map = {
        int(label): float(probability)
        for label, probability in zip(
            classes,
            probabilities
        )
    }

    labels = {
        0: "Real",
        1: "Fake",
    }

    prediction_name = labels.get(
        prediction,
        str(prediction)
    )

    confidence = probability_map.get(
        prediction,
        0.0
    )

    result_html = f"""
    <div class="prediction-card">

        <div class="result-label">
            GossipCop model prediction
        </div>

        <h2>{prediction_name}</h2>

        <p>
            Model confidence: {confidence:.1%}
        </p>

        <p class="small-note">
            This is a machine-learning prediction,
            not independent factual verification.
        </p>

    </div>
    """

    bars = ""

    for label in [0, 1]:

        probability = probability_map.get(
            label,
            0.0
        )

        name = labels[label]

        bars += f"""
        <div class="prob-row">

            <div class="prob-label">
                <span>{name}</span>
                <strong>{probability:.1%}</strong>
            </div>

            <div class="prob-track">

                <div class="prob-fill"
                     style="width:{probability * 100:.2f}%">
                </div>

            </div>

        </div>
        """

    return result_html, bars


# ============================================================
# 9. LIAR FEATURE PREPARATION
# ============================================================

def prepare_liar_text(
    statement,
    subject,
    speaker,
    job,
    party,
    context
):

    return (
        f"Statement: {statement} "
        f"Subject: {subject or 'unknown'} "
        f"Speaker: {speaker or 'unknown'} "
        f"Job: {job or 'unknown'} "
        f"Party: {party or 'unknown'} "
        f"Context: {context or 'unknown'}"
    )


# ============================================================
# 10. CLAIM ANALYSIS
# ============================================================

def analyze_claim(
    statement,
    category,
    subject,
    speaker,
    job,
    party,
    context
):

    if not statement or not statement.strip():

        return (
            "<div class='notice'>Please enter a claim.</div>",
            "",
            ""
        )

    # Evidence retrieval works for ALL five categories.
    evidence_html = search_evidence(
        statement,
        category
    )

    # LIAR classification is only for political claims.
    if category.strip().casefold() != "us political claims":

        notice = f"""
        <div class="notice">

            <strong>Evidence retrieval mode</strong>

            <p>
                This category uses semantic search against
                collected fact-check records.
            </p>

            <p>
                It does not use the LIAR classifier.
            </p>

        </div>
        """

        return (
            notice,
            "",
            evidence_html
        )

    # Prepare political claim using the same
    # feature structure used during LIAR training.
    liar_text = prepare_liar_text(
        statement,
        subject,
        speaker,
        job,
        party,
        context
    )

    vector = liar_vectorizer.transform(
        [liar_text]
    )

    prediction = int(
        liar_model.predict(vector)[0]
    )

    probabilities = liar_model.predict_proba(
        vector
    )[0]

    classes = list(
        liar_model.classes_
    )

    prediction_label = LIAR_LABELS.get(
        prediction,
        str(prediction)
    )

    probability_map = {
        int(label): float(probability)
        for label, probability in zip(
            classes,
            probabilities
        )
    }

    confidence = probability_map.get(
        prediction,
        0.0
    )

    result_html = f"""
    <div class="prediction-card">

        <div class="result-label">
            LIAR classifier prediction
        </div>

        <h2>{html.escape(prediction_label)}</h2>

        <p>
            Prediction confidence: {confidence:.1%}
        </p>

        <p class="small-note">
            This is a six-class machine-learning prediction,
            not a verified factual verdict.
        </p>

    </div>
    """

    probability_html = ""

    for label in range(6):

        probability = probability_map.get(
            label,
            0.0
        )

        label_name = LIAR_LABELS[label]

        probability_html += f"""
        <div class="prob-row">

            <div class="prob-label">

                <span>{label_name}</span>

                <strong>{probability:.1%}</strong>

            </div>

            <div class="prob-track">

                <div class="prob-fill"
                     style="width:{probability * 100:.2f}%">
                </div>

            </div>

        </div>
        """

    return (
        result_html,
        probability_html,
        evidence_html
    )


# ============================================================
# 11. MODERN TRUTHLENS DESIGN
# ============================================================

CSS = """
.gradio-container {
    max-width: 1150px !important;
    margin: auto !important;
    background: #f5f7fb !important;
}

#main-header {
    background: linear-gradient(120deg, #101d3a, #2457a6);
    color: white;
    padding: 35px;
    border-radius: 18px;
    margin-bottom: 22px;
}

#main-header h1 {
    font-size: 36px;
    margin-bottom: 8px;
}

#main-header p {
    color: #e0eaff;
    font-size: 15px;
}

.prediction-card {
    background: white;
    border: 1px solid #dce4f0;
    border-radius: 14px;
    padding: 22px;
    margin: 12px 0;
}

.prediction-card h2 {
    color: #2457a6;
    font-size: 30px;
    margin: 8px 0;
}

.result-label {
    color: #65758b;
    font-size: 13px;
    font-weight: 600;
    text-transform: uppercase;
}

.prob-row {
    margin: 15px 0;
}

.prob-label {
    display: flex;
    justify-content: space-between;
    margin-bottom: 6px;
}

.prob-track {
    height: 10px;
    background: #e6ebf3;
    border-radius: 20px;
    overflow: hidden;
}

.prob-fill {
    height: 100%;
    background: linear-gradient(90deg, #3478db, #63a5ff);
    border-radius: 20px;
}

.evidence-card {
    background: white;
    border: 1px solid #dce4f0;
    border-radius: 12px;
    padding: 18px;
    margin: 12px 0;
}

.evidence-top {
    display: flex;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
}

.evidence-top strong {
    color: #183b70;
}

.evidence-claim {
    color: #26364d;
    line-height: 1.6;
}

.rating {
    background: #edf2fa;
    padding: 5px 10px;
    border-radius: 7px;
    font-size: 12px;
}

.evidence-meta {
    display: flex;
    gap: 18px;
    flex-wrap: wrap;
    color: #65758b;
    font-size: 12px;
}

.evidence-link {
    margin-top: 12px;
}

.evidence-link a {
    color: #2466bd;
    font-weight: 600;
    text-decoration: none;
}

.notice {
    background: #edf4ff;
    border-left: 4px solid #3478db;
    padding: 17px;
    border-radius: 8px;
    margin: 12px 0;
    color: #243c60;
}

.small-note {
    color: #68778d;
    font-size: 12px;
    line-height: 1.5;
}

.results-heading h3 {
    color: #183b70;
}

footer {
    display: none !important;
}
"""


# ============================================================
# 12. BUILD GRADIO APPLICATION
# ============================================================

with gr.Blocks(
    theme=gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="slate"
    ),
    css=CSS,
    title="TruthLens AI"
) as demo:

    gr.HTML("""
    <div id="main-header">

        <h1>🔎 TruthLens AI</h1>

        <p>
            AI-powered misinformation analysis
            and evidence-based fact-check retrieval.
        </p>

    </div>
    """)

    with gr.Tabs():

        # ----------------------------------------------------
        # NEWS HEADLINE ANALYSIS
        # ----------------------------------------------------

        with gr.Tab("📰 News Headline Analysis"):

            gr.Markdown(
                "## Analyze a news headline"
            )

            headline_input = gr.Textbox(
                label="News headline",
                placeholder="Enter a news headline...",
                lines=3
            )

            gossip_button = gr.Button(
                "Analyze headline",
                variant="primary"
            )

            gossip_result = gr.HTML()

            gossip_probabilities = gr.HTML()

            gossip_button.click(
                fn=analyze_gossipcop,
                inputs=[headline_input],
                outputs=[
                    gossip_result,
                    gossip_probabilities
                ]
            )

        # ----------------------------------------------------
        # CLAIM ANALYSIS
        # ----------------------------------------------------

        with gr.Tab("🔍 Claim Analysis"):

            gr.Markdown(
                "## Analyze a claim"
            )

            gr.Markdown(
                "Select a category and enter the statement "
                "you want to investigate."
            )

            category_input = gr.Dropdown(
                choices=CATEGORIES,
                value="US political claims",
                label="Claim category"
            )

            statement_input = gr.Textbox(
                label="Claim or statement",
                placeholder="Enter a claim...",
                lines=4
            )

            with gr.Accordion(
                "Additional information (optional)",
                open=False
            ):

                subject_input = gr.Textbox(
                    label="Subject or topic"
                )

                speaker_input = gr.Textbox(
                    label="Speaker"
                )

                job_input = gr.Textbox(
                    label="Speaker's job or position"
                )

                party_input = gr.Textbox(
                    label="Political party"
                )

                context_input = gr.Textbox(
                    label="Context"
                )

            claim_button = gr.Button(
                "Analyze claim",
                variant="primary"
            )

            claim_result = gr.HTML()

            gr.Markdown(
                "### Classification probabilities"
            )

            claim_probabilities = gr.HTML()

            gr.Markdown(
                "### Supporting evidence"
            )

            evidence_result = gr.HTML()

            claim_button.click(
                fn=analyze_claim,
                inputs=[
                    statement_input,
                    category_input,
                    subject_input,
                    speaker_input,
                    job_input,
                    party_input,
                    context_input
                ],
                outputs=[
                    claim_result,
                    claim_probabilities,
                    evidence_result
                ]
            )

    # --------------------------------------------------------
    # ABOUT SECTION
    # --------------------------------------------------------

    gr.Markdown("""
    ---

    ## About TruthLens AI

    TruthLens AI combines machine-learning classification
    and semantic retrieval of published fact-check evidence.

    ### Supported categories

    1. US political claims
    2. Artificial intelligence claims
    3. Climate change claims
    4. Technology claims
    5. Vaccine health claims

    ### How the system works

    - Political claims use the LIAR six-class classifier
      and semantic evidence retrieval.
    - Other categories use semantic evidence retrieval.
    - News headlines use the GossipCop classification model.
    - Evidence results show original publishers, ratings,
      review dates, and article links.

    ### Important limitations

    - The LIAR classifier was trained on political claims.
    - Other categories do not have separate trained
      truth-classification models.
    - Similarity measures textual similarity, not truth.
    - Publisher ratings reflect the original fact-checker's
      assessment.
    - Evidence coverage depends on the available dataset.
    - Technology currently has limited evidence coverage.

    **TruthLens AI is a research and educational tool.
    Always consult original sources before drawing conclusions.**
    """)


# ============================================================
# 13. LAUNCH
# ============================================================

if __name__ == "__main__":

    print("\nStarting TruthLens AI...")

    demo.launch()
