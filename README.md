# TruthLens AI: Social Media Misinformation Detection

**Mercy University | Graduate Computer Science Project**

TruthLens AI is a misinformation detection and evidence-retrieval project that combines machine learning, natural language processing (NLP), and semantic search to help users examine potentially misleading news headlines and claims.

The project includes comparative machine-learning experiments, explainable AI analysis, and an interactive Gradio application.

> **Important:** TruthLens AI is a research and educational tool. Its predictions and retrieved evidence do not independently establish whether a statement is true or false.

---

## 1. Project Objectives

The main objectives are to:

- Prepare and analyze misinformation datasets.
- Develop and compare machine-learning classification models.
- Identify patterns in real and fake news headlines.
- Apply explainable AI techniques using SHAP and LIME.
- Build a semantic evidence-retrieval system.
- Develop an interactive application for analyzing headlines and claims.
- Evaluate model performance and retrieval relevance.

## 2. Project Architecture

TruthLens AI combines three main components.

### A. News Headline Classification

The GossipCop dataset is used to train a binary classification model.

The application uses:

- TF-IDF vectorization.
- Logistic Regression.
- Real/Fake prediction probabilities.

The model predicts whether a headline resembles examples labeled Real or Fake in its training dataset.

### B. Political Claim Classification

The LIAR dataset is used for six-class political claim classification.

The six prediction labels are:

1. Pants-fire
2. False
3. Barely-true
4. Half-true
5. Mostly-true
6. True

The model uses the statement and available speaker metadata, including subject, speaker, job title, party affiliation, and context.

The LIAR model achieved approximately 27.31% accuracy and 26.96% Macro F1. These results indicate that six-class political claim classification remains challenging.

### C. Semantic Evidence Retrieval

The evidence-retrieval system uses Sentence Transformers and cosine similarity to find published fact-check records related to a submitted claim.

The embedding model is:

`sentence-transformers/all-MiniLM-L6-v2`

The system retrieves relevant records and displays:

- Original claim or fact-check statement.
- Publisher.
- Publisher's original rating.
- Semantic similarity.
- Review date.
- Original article link.

The retrieval system supports five categories:

| Category | Method |
|---|---|
| US political claims | LIAR classification + evidence retrieval |
| Artificial intelligence claims | Evidence retrieval |
| Climate change claims | Evidence retrieval |
| Technology claims | Evidence retrieval |
| Vaccine health claims | Evidence retrieval |

**Important distinction:** Only political claims use the LIAR classifier in the claim-analysis application. The other four categories use semantic evidence retrieval, not separate trained truth-classification models.

## 3. Datasets

The project uses multiple datasets and published fact-check records.

### News classification datasets

- GossipCop
- BuzzFeed
- PolitiFact
- LIAR

The final comparative headline-classification experiments use the cleaned GossipCop dataset.

### Evidence dataset

The final evidence dataset contains **39 fact-check records**.

| Category | Records |
|---|---:|
| US political claims | 10 |
| Vaccine health claims | 10 |
| Climate change claims | 10 |
| Artificial intelligence claims | 8 |
| Technology claims | 1 |
| **Total** | **39** |

Evidence records include publishers such as FactCheck.org, VOA, and DW.com.

Technology evidence is particularly limited because the dataset contains only one technology record.

## 4. Machine Learning Models

Five approaches were compared during the headline-classification experiments.

1. TF-IDF + Logistic Regression
2. MiniLM + Logistic Regression
3. Probability Averaging
4. Hybrid XGBoost with text features
5. Hybrid XGBoost without text features

### Validation results

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| TF-IDF + Logistic Regression | 82.70% | 77.44% |
| MiniLM + Logistic Regression | 76.09% | 71.32% |
| Probability Averaging | 81.79% | 76.76% |
| Hybrid XGBoost with text | 80.11% | 75.57% |
| Hybrid XGBoost without text | 80.37% | 75.92% |

TF-IDF + Logistic Regression achieved the strongest validation Macro F1 and was selected as the best validation model.

### Final test results

| Metric | Result |
|---|---:|
| Test Accuracy | 81.31% |
| Macro F1 | 75.55% |
| Fake Recall | 70.97% |
| False Positives | 370 |
| False Negatives | 207 |

The held-out test set was used for final evaluation after model selection.

## 5. Explainable AI

The project uses two explainability techniques:

**SHAP (SHapley Additive exPlanations)**

SHAP was used to examine feature contributions in the hybrid XGBoost model.

**LIME (Local Interpretable Model-agnostic Explanations)**

LIME was used to inspect the word-level contributions to individual headline predictions.

These explanations help interpret model behavior. They do not prove that a particular word causes misinformation.

## 6. Evidence Retrieval Evaluation

The evidence-retrieval system was evaluated using five test queries across the five categories.

The evaluation included manual relevance judgments.

| Evaluation metric | Result |
|---|---:|
| Retrieved results manually evaluated | 14 |
| Relevant results | 9 |
| Not relevant results | 5 |
| Overall retrieval precision | 64.3% |

This is a small exploratory evaluation, not a comprehensive benchmark.

The results show that semantic search can retrieve related fact-check records, although some retrieved records may not directly answer the submitted claim.

### Interactive application testing

All five categories were tested in the Gradio application:

- US political claims
- Artificial intelligence claims
- Climate change claims
- Technology claims
- Vaccine health claims

The tests confirmed that the application successfully routes claims to the appropriate classification or retrieval component and displays matching evidence when available.

## 7. Interactive Application

The application is built using Gradio.

It provides two main sections:

**News Headline Analysis**
- Enter a news headline.
- Receive a Real/Fake prediction.
- View prediction probabilities.

**Claim Analysis**
- Select a claim category.
- Enter a claim.
- Provide optional political speaker metadata.
- View LIAR classification results for political claims.
- Retrieve matching fact-check evidence.
- Open the original publisher's article.

### Application limitations

- Headline predictions reflect patterns learned from the GossipCop dataset.
- The LIAR classifier has limited six-class prediction performance.
- Evidence retrieval depends on the records available in the dataset.
- Technology evidence currently contains only one record.
- Semantic similarity measures textual similarity, not factual accuracy.
- Publisher ratings are reported as the original publisher's assessments.
- Retrieved evidence may be related to a claim without directly verifying it.

## 8. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Sentence Transformers
- MiniLM
- TF-IDF
- Logistic Regression
- XGBoost
- SHAP
- LIME
- Matplotlib
- Seaborn
- Gradio
- Jupyter Notebook

## 9. Project Structure

```text
misinformation/
│
├── app.py
├── README.md
├── requirements.txt
├── requirements-app.txt
│
├── data/
│   ├── raw/
│   └── processed/
│       └── evidence/
│           └── final_evidence_dataset.csv
│
├── models/
│   ├── tfidf_logistic_regression.pkl
│   ├── tfidf_vectorizer.pkl
│   ├── liar_logistic_regression.pkl
│   ├── liar_tfidf_vectorizer.pkl
│   ├── minilm_logistic_regression.pkl
│   ├── hybrid_xgboost_model.pkl
│   └── hybrid_xgboost_no_text_model.pkl
│
├── notebooks/
│
├── reports/
│
└── model_comparison_macro_f1.png
```

Some directories may contain additional files generated during experimentation.

## 10. Installation and Usage

### Requirements

- Python 3.10 or later
- pip
- Git

### Step 1: Clone the repository

```bash
git clone https://github.com/Wendyamemile/misinformation.git
```

### Step 2: Enter the project directory

```bash
cd misinformation
```

### Step 3: Create a virtual environment

```bash
python -m venv venv
```

### Step 4: Activate the environment

On macOS or Linux:

```bash
source venv/bin/activate
```

### Step 5: Install application dependencies

```bash
pip install -r requirements-app.txt
```

For the complete research and notebook environment, install:

```bash
pip install -r requirements.txt
```

### Step 6: Prepare required files

Ensure the following files are available locally:

- GossipCop model and TF-IDF vectorizer.
- LIAR model and TF-IDF vectorizer.
- `data/processed/evidence/final_evidence_dataset.csv`.

The application also downloads or loads the Sentence Transformers embedding model.

If datasets or model artifacts are not included in the repository, obtain them from the project's prepared local files.

### Step 7: Run the application

```bash
python app.py
```

Open the local application in your browser:

```text
http://127.0.0.1:7860
```

## 11. Limitations and Future Improvements

The project has several limitations:

1. The headline classifier is trained using a specific news dataset and may not generalize to all news sources.
2. The LIAR model has relatively low accuracy on its six-class task.
3. The evidence dataset is small, with only 39 records.
4. Technology evidence has only one record.
5. Semantic similarity does not prove factual accuracy.
6. The system does not independently verify every claim against all available sources.

Future improvements include:

- Collecting more fact-check records across all categories.
- Expanding technology evidence coverage.
- Improving political claim classification.
- Testing on additional and more recent datasets.
- Improving retrieval precision through expanded evaluation.
- Adding more sources and source-quality analysis.
- Improving model calibration and generalization.

## 12. Conclusion

TruthLens AI demonstrates how machine learning, natural language processing, explainable AI, and semantic search can be combined in a misinformation analysis application.

The project compares several classification approaches, evaluates their performance, applies SHAP and LIME to interpret model behavior, and develops a Gradio application that combines headline classification with evidence retrieval.

The system is designed to support research and critical evaluation of potentially misleading information. It should be used as an assistance tool rather than an automatic authority on factual truth.

---

**Academic Project**

Developed as part of graduate-level Computer Science coursework at Mercy University.

**Repository:** https://github.com/Wendyamemile/misinformation