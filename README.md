# Explainable Hybrid Machine Learning System for Social Media Misinformation Detection

## 1. Project Overview

This project develops a machine learning system for social media-related misinformation detection using Natural Language Processing (NLP), traditional machine learning, semantic embeddings, and explainable artificial intelligence.

The project explores three complementary components:

1. **Binary misinformation classification:** Classifies news headlines as Real or Fake using the GossipCop dataset.
2. **Multi-class political statement classification:** Classifies political statements into six truthfulness categories using the LIAR dataset.
3. **Evidence retrieval:** Searches published fact-check reviews related to submitted claims using the Google Fact Check Tools API and semantic similarity.

The classification experiments compare multiple approaches, including TF-IDF, MiniLM sentence embeddings, probability averaging, and hybrid XGBoost models.

Explainable AI techniques, including SHAP and LIME, are also explored to better understand model predictions.

An interactive demonstration allows users to enter a headline and receive a prediction with associated probabilities.

**Important:** This project combines machine learning classification and evidence retrieval. A model prediction does not independently establish whether a claim is factually true or false. Retrieved fact-check reviews are references to published assessments, not independent proof.

## 2. Project Objectives

The main objectives are:

- Explore and preprocess misinformation-related datasets.
- Build a TF-IDF machine learning baseline.
- Build a semantic text classification model using MiniLM embeddings.
- Compare individual models and hybrid approaches.
- Investigate whether combining model predictions improves classification performance.
- Explore multi-class political statement classification.
- Apply SHAP and LIME to explain model behavior.
- Analyze false positive and false negative predictions.
- Retrieve related published fact-check reviews using semantic search.
- Evaluate evidence retrieval relevance.
- Develop an interactive headline prediction demonstration.

## 3. Datasets

This project uses two main classification datasets and a separate collection of published fact-check reviews.

### 3.1 GossipCop Dataset

The GossipCop dataset was obtained from a FakeNewsNet-related Kaggle dataset.

The original dataset contains news-related information from three sources:

- GossipCop
- PolitiFact
- BuzzFeed

#### Dataset selection

After examining the original files, the following decisions were made:

- GossipCop was selected for the final binary classification experiments.
- PolitiFact fake and real files were exact duplicates and therefore were not treated as separate classes.
- BuzzFeed was excluded from the final experiments.

#### Final dataset

After preprocessing and removing duplicate normalized headlines, the final GossipCop dataset contained:

| Category | Number of records |
|---|---:|
| Real | 15,827 |
| Fake | 4,754 |
| **Total** | **20,581** |

The dataset is imbalanced, with approximately 76.9% Real and 23.1% Fake records.

### 3.2 LIAR Dataset

The LIAR dataset was used to explore multi-class political statement classification.

Unlike GossipCop, which uses binary Real and Fake labels, LIAR contains six truthfulness categories:

- Pants-fire
- False
- Barely-true
- Half-true
- Mostly-true
- True

#### Dataset distribution

| Dataset | Records |
|---|---:|
| Training | 10,240 |
| Validation | 1,284 |
| Testing | 1,267 |
| **Total** | **12,791** |

#### Label mapping

| Label | Numeric value |
|---|---:|
| Pants-fire | 0 |
| False | 1 |
| Barely-true | 2 |
| Half-true | 3 |
| Mostly-true | 4 |
| True | 5 |

### 3.3 Published Fact-Check Evidence Dataset

A separate evidence dataset was collected using the Google Fact Check Tools API.

The dataset contains published fact-check reviews covering five topics.

| Topic | Records |
|---|---:|
| Political claims | 10 |
| Vaccine claims | 10 |
| Climate change | 10 |
| Artificial intelligence | 8 |
| Technology | 1 |
| **Total** | **39** |

The dataset includes available information such as:

- Fact-check claim
- Publisher
- Original publisher rating
- Article URL
- Review date
- Search topic

For the AI-related records, an additional category was used to distinguish AI technology claims from AI-generated media claims.

**Important:** The evidence dataset contains published fact-check reviews. It is not a comprehensive collection of all available fact-checks on these subjects.

### Dataset access

The original classification datasets are not included in this GitHub repository because of dataset redistribution and licensing considerations.

To reproduce the project:

1. Download the appropriate datasets from Kaggle.
2. Create the `data/raw/` directory.
3. Place the original dataset files inside `data/raw/`.
4. Run the relevant preprocessing notebooks.

The processed classification datasets and train, validation, and test CSV files are excluded from GitHub.

The collected evidence dataset and evaluation reports may be included in the repository if their contents and source terms permit redistribution.

## 4. Data Preprocessing

### 4.1 GossipCop preprocessing

The preprocessing workflow included:

- Inspecting the original dataset files.
- Handling missing values.
- Removing duplicate records.
- Identifying conflicting headlines.
- Checking URL duplicates and conflicts.
- Normalizing headlines before duplicate detection.
- Creating a cleaned dataset.
- Examining class distributions and headline characteristics.

The final cleaned dataset contains 20,581 records.

#### Train, validation, and test split

The dataset was divided using stratified sampling:

| Dataset | Records | Percentage |
|---|---:|---:|
| Training | 14,406 | 70% |
| Validation | 3,087 | 15% |
| Testing | 3,088 | 15% |

A random state of 42 was used to support reproducibility.

### 4.2 LIAR preprocessing

The LIAR preprocessing workflow included:

- Loading the training, validation, and test datasets.
- Inspecting statement text and metadata.
- Mapping the six truthfulness labels to numeric values.
- Handling missing metadata values.
- Examining statement length distributions.
- Preparing statement-only and statement-plus-metadata features.

Missing metadata strings were filled with `unknown`, while missing count fields were filled with zero.

This count-field assumption should be considered when interpreting the results.

### 4.3 Evidence dataset preprocessing

The evidence retrieval workflow included:

- Collecting published fact-check reviews through API searches.
- Inspecting retrieved claims and publishers.
- Removing duplicate records.
- Reviewing AI-related search results manually.
- Excluding unrelated AI search results.
- Combining the corrected records into a final evidence dataset.

The final evidence dataset contains 39 records.

## 5. GossipCop Classification Methodology

Five model configurations were investigated.

### 5.1 TF-IDF + Logistic Regression

TF-IDF converts text into numerical features based on word importance.

A Logistic Regression classifier uses these features to predict whether a headline belongs to the Real or Fake class.

Configuration:

- Maximum features: 10,000
- N-gram range: (1, 2)
- Stop words: English
- Maximum iterations: 1,000
- Class weighting: Balanced

### 5.2 MiniLM + Logistic Regression

The `all-MiniLM-L6-v2` sentence-transformer model generates semantic embeddings.

Each headline is represented by a 384-dimensional vector.

Logistic Regression is then trained on these embeddings.

### 5.3 Probability Averaging

This approach combines the prediction probabilities from:

- TF-IDF + Logistic Regression
- MiniLM + Logistic Regression

The two probabilities are averaged to produce a final prediction.

### 5.4 Hybrid XGBoost with Handcrafted Features

An XGBoost classifier combines out-of-fold predictions from the TF-IDF and MiniLM models with additional headline characteristics.

The handcrafted features include:

- Headline length
- Number of exclamation marks
- Number of question marks
- Number of commas
- Number of periods
- Number of uppercase characters

### 5.5 Hybrid XGBoost without Handcrafted Features

This ablation experiment uses only the TF-IDF and MiniLM prediction probabilities.

The purpose is to investigate whether additional headline characteristics improve model performance.

## 6. GossipCop Model Evaluation

Macro F1-score was selected as the primary validation metric because the dataset contains imbalanced classes.

### 6.1 Validation results

| Model | Accuracy | Precision | Recall | F1 | Macro F1 |
|---|---:|---:|---:|---:|---:|
| TF-IDF + Logistic Regression | 0.8270 | 0.6014 | 0.7447 | 0.6654 | **0.7744** |
| MiniLM + Logistic Regression | 0.7609 | 0.4888 | 0.7644 | 0.5963 | 0.7132 |
| Probability Averaging | 0.8179 | 0.5806 | 0.7630 | 0.6594 | 0.7676 |
| Hybrid XGBoost with Text Features | 0.8011 | 0.5475 | 0.8008 | 0.6503 | 0.7557 |
| Hybrid XGBoost without Text Features | 0.8037 | 0.5511 | 0.8093 | 0.6557 | 0.7592 |

The TF-IDF + Logistic Regression model achieved the highest validation Macro F1-score of **0.7744**.

The handcrafted features did not improve the performance of the hybrid XGBoost model in this experiment.

### 6.2 Final test results

The best validation model, TF-IDF + Logistic Regression, was evaluated on the held-out test dataset.

| Metric | Test result |
|---|---:|
| Accuracy | 81.31% |
| Fake precision | 57.76% |
| Fake recall | 70.97% |
| Fake F1-score | 63.69% |
| Macro F1-score | **75.55%** |

#### Test confusion matrix

| | Predicted Real | Predicted Fake |
|---|---:|---:|
| Actual Real | 2,005 | 370 |
| Actual Fake | 207 | 506 |

The model correctly classified 2,005 Real headlines and 506 Fake headlines.

The test results show that the model can identify patterns associated with both classes, although some headlines are still incorrectly classified.

## 7. LIAR Multi-Class Classification

The LIAR experiment investigates whether political statements can be classified into six truthfulness categories using text and metadata.

### 7.1 Models and features

Two TF-IDF approaches were investigated:

**Statement-only TF-IDF**

Uses the statement text to generate numerical features for classification.

**Statement and metadata TF-IDF**

Combines statement text with available metadata, including speaker information and historical statement counts.

### 7.2 Validation results

| Approach | Validation Accuracy | Validation Macro F1 |
|---|---:|---:|
| Statement-only TF-IDF | 0.2383 | 0.2234 |
| Statement + Metadata TF-IDF | 0.2780 | 0.2833 |

The statement-plus-metadata approach achieved better validation performance in this experiment.

### 7.3 Test results

The selected statement-plus-metadata approach achieved:

| Metric | Test result |
|---|---:|
| Accuracy | 27.31% |
| Macro F1-score | 0.2696 |

The results demonstrate the difficulty of multi-class political statement classification.

**Important:** LIAR's six truthfulness categories are not directly interchangeable with GossipCop's binary Real/Fake labels. Their results are evaluated separately.

## 8. Explainable AI: SHAP and LIME

Explainability techniques were explored to better understand model predictions.

### SHAP

SHAP was applied to the hybrid XGBoost model without handcrafted features.

The analysis examined the contribution of the two input features:

| Feature | SHAP importance |
|---|---:|
| TF-IDF probability | 1.291425 |
| MiniLM probability | 0.555008 |

The TF-IDF probability had a greater influence on the hybrid model than the MiniLM probability in this experiment.

### LIME

LIME was used to explain individual headline predictions.

It identifies words and text features that contribute to a model's prediction for a particular headline.

An example explanation was generated and saved as an HTML report.

**Note:** SHAP and LIME explanations describe the behavior of the models being analyzed. They do not prove that a particular word causes misinformation.

## 9. Error Analysis

The final GossipCop test evaluation identified 577 incorrect predictions.

| Error type | Number |
|---|---:|
| False positives (Real predicted as Fake) | 370 |
| False negatives (Fake predicted as Real) | 207 |
| **Total errors** | **577** |

### False positives

Some Real headlines were classified as Fake.

Examples included entertainment headlines containing celebrity names and dramatic wording.

One possible explanation is that the model learned associations between certain words and the Fake class from the training dataset.

### False negatives

Some Fake headlines were classified as Real.

Examples included headlines written in a conventional news style.

This suggests that writing style alone is not sufficient to reliably determine whether a headline is true or false.

## 10. Evidence Retrieval System

The evidence retrieval component helps users discover published fact-check reviews related to a submitted claim.

It is designed to complement the classification models by providing access to related external fact-check information.

### 10.1 Google Fact Check Tools API

The project uses the Google Fact Check Tools API to search for published fact-check claims and reviews.

The API returns available information such as:

- Claim text
- Publisher
- Original rating
- Article URL
- Review date

The collected records were inspected, cleaned, and combined into a final evidence dataset containing 39 reviews.

### 10.2 Semantic Embeddings

The `all-MiniLM-L6-v2` sentence-transformer model is used to generate embeddings for the fact-check claims.

Each claim is represented by a 384-dimensional vector.

The embeddings allow the system to compare claims based on semantic meaning rather than relying only on exact keyword matches.

### 10.3 Cosine Similarity

Cosine similarity measures the similarity between the submitted claim embedding and stored fact-check embeddings.

The system calculates similarity scores and ranks the retrieved fact-check reviews.

A higher similarity score indicates greater semantic similarity between the query and a stored claim. It does not establish factual accuracy or relevance by itself.

### 10.4 Semantic Search Function

The retrieval function:

1. Accepts a user query.
2. Generates its sentence embedding.
3. Calculates cosine similarity against stored claim embeddings.
4. Filters results using a similarity threshold.
5. Sorts matching results by similarity.
6. Returns the highest-ranked fact-check reviews.

The implementation uses a default similarity threshold of 0.35 and a default maximum of five results.

### 10.5 Retrieval Testing

Five test queries were used to explore retrieval performance across different subjects:

- Political claims
- Vaccine claims
- Climate change
- Artificial intelligence
- Technology

The initial retrieval tests returned 14 results for manual relevance evaluation.

### 10.6 Manual Relevance Evaluation

Each retrieved result was manually assessed:

- `1` = Relevant to the test query.
- `0` = Not relevant to the test query.

The evaluation produced the following results:

| Category | Total results | Relevant results | Precision |
|---|---:|---:|---:|
| AI | 1 | 1 | 100% |
| Climate | 5 | 3 | 60% |
| Political | 2 | 1 | 50% |
| Technology | 1 | 1 | 100% |
| Vaccine | 5 | 3 | 60% |
| **Overall** | **14** | **9** | **64.3%** |

Overall retrieval precision was calculated as:

\[
Precision = \frac{9}{14} = 0.643
\]

The system retrieved nine relevant results out of fourteen manually reviewed results.

AI and Technology each returned only one result. Their 100% precision values should therefore not be interpreted as evidence of consistently strong performance in those categories.

### 10.7 Evaluation Limitations

The retrieval evaluation has several limitations:

- Only five test queries were used.
- Only fourteen retrieved results were manually evaluated.
- Manual relevance judgments may involve subjectivity.
- Topic coverage is uneven.
- Technology has only one fact-check review in the current dataset.
- Similarity scores do not guarantee that retrieved reviews directly answer a query.

The evaluation is an initial exploratory assessment, not a comprehensive retrieval benchmark.

### 10.8 Important Distinction

The evidence retrieval component does not independently determine whether a claim is true or false.

It retrieves related published fact-check reviews. Ratings belong to their original publishers and should be interpreted in their original context.

Users should consult the original article and its supporting evidence before drawing conclusions.

## 11. Interactive Demonstration

An interactive demonstration was developed using Jupyter Notebook and `ipywidgets`.

Users can:

1. Enter a news headline.
2. Click the Predict button.
3. Receive a Real or Fake prediction.
4. View the predicted probabilities.

Example predictions:

| Headline | Prediction | Real probability | Fake probability |
|---|---|---:|---:|
| NASA announces new mission to explore the Moon | Real | 80.17% | 19.83% |
| Celebrity reveals shocking secret that will change everyone's life forever | Real | 67.66% | 32.34% |
| Kim Kardashian shares new family photos on Instagram | Real | 70.51% | 29.49% |
| Scientists discover a secret planet that gives humans eternal life | Real | 62.22% | 37.78% |
| Government confirms that smartphones can read people's dreams | Real | 73.17% | 26.83% |
| Millionaire gives every person who shares his post one million dollars | Real | 91.28% | 8.72% |

These examples demonstrate model behavior, not verified factual classifications.

The results also illustrate an important limitation: a headline can sound unrealistic or sensational and still receive a Real prediction.

## 12. Project Structure

The main project structure is organized as follows:

```text
misinformation/
│
├── data/
│   ├── raw/
│   ├── processed/
│   │   └── evidence/
│   │       ├── corrected_fact_checks.csv
│   │       ├── ai_fact_checks_clean.csv
│   │       └── final_evidence_dataset.csv
│   └──
│
├── models/
│
├── notebooks/
│   ├── 01_dataset_quality_inspection.ipynb
│   ├── 02_tfidf_baseline.ipynb
│   ├── 03_minilm_baseline.ipynb
│   ├── 04_probability_averaging.ipynb
│   ├── 05_hybrid_xgboost.ipynb
│   ├── 06_model_evaluation.ipynb
│   ├── 07_error_analysis.ipynb
│   ├── 08_interactive_demo.ipynb
│   ├── 09_liar_classification.ipynb
│   └── 10_evidence_retrieval.ipynb
│
├── reports/
│   ├── evidence_retrieval_test_results.csv
│   ├── manual_retrieval_evaluation.csv
│   ├── retrieval_precision_summary.csv
│   └── evidence_retrieval_evaluation.md
│
├── .env
├── .gitignore
├── README.md
└── requirements.txt
```

**Note:** This is a representation of the project's main organization. Some generated files and directories may differ depending on the local development environment.

The `data/` directory is not uploaded to GitHub when it contains excluded datasets or files.

## 13. Installation and Usage

### Requirements

- Python 3.10 or later
- Jupyter Notebook or JupyterLab
- Kaggle dataset files
- Google Fact Check Tools API key for evidence collection

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Enter the project directory

```bash
cd misinformation
```

Use the actual directory name created by your clone command if it is different.

### Step 3: Create a virtual environment

```bash
python -m venv venv
```

### Step 4: Activate the environment

On macOS or Linux:

```bash
source venv/bin/activate
```

### Step 5: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Download and prepare the datasets

Download the required classification datasets from Kaggle and place the original CSV files in:

```text
data/raw/
```

Run the preprocessing notebooks to prepare the classification datasets.

### Step 7: Configure the Google Fact Check Tools API

To use the evidence collection component:

1. Create a Google Cloud project.
2. Enable the Fact Check Tools API.
3. Create an API key.
4. Create a `.env` file in the project root.

Add the following variable to `.env`:

```env
GOOGLE_FACT_CHECK_API_KEY=your_api_key_here
```

Replace `your_api_key_here` with your own API key.

**Security:** Never commit `.env` or expose your API key in GitHub, notebooks, screenshots, or public documentation.

### Step 8: Launch JupyterLab

```bash
jupyter lab
```

Open the notebooks in the `notebooks/` directory.

### Step 9: Run the notebooks

The main workflow is organized as follows:

- Notebooks 01–08: GossipCop classification, model comparison, explainability, error analysis, and interactive demonstration.
- Notebook 09: LIAR multi-class classification.
- Notebook 10: Evidence collection, semantic search, and retrieval evaluation.

**Important:** The interactive demonstration and model evaluation require the appropriate processed data and saved model files to be available locally.

## 14. Technologies Used

### Programming and Data Processing

- Python
- Pandas
- NumPy

### Machine Learning

- Scikit-learn
- Logistic Regression
- XGBoost
- TF-IDF

### Natural Language Processing

- Sentence Transformers
- MiniLM (`all-MiniLM-L6-v2`)

### Evidence Retrieval

- Google Fact Check Tools API
- Requests
- Python-dotenv
- Cosine Similarity
- Semantic Search

### Explainable AI

- SHAP
- LIME

### Visualization and Development

- Matplotlib
- Seaborn
- Jupyter Notebook
- IPyWidgets

## 15. Project Limitations

This project has several limitations.

1. **Dataset coverage:** The final binary classification experiments use GossipCop only.
2. **Text-only classification:** The classification model does not analyze article content, images, videos, or external sources.
3. **Not a fact-checker:** Classification predictions reflect patterns learned from dataset labels and do not independently verify factual claims.
4. **Dataset imbalance:** The GossipCop Real class contains substantially more examples than the Fake class.
5. **Generalization:** Performance on other datasets or current social media content may differ.
6. **Data splitting:** Exact normalized duplicate headlines were removed before splitting, but similar non-identical headlines may still occur across splits.
7. **Stacking methodology:** Although classifier predictions were generated out of fold, the TF-IDF vectorizer was fitted on the full training set before fold generation. Therefore, the feature extraction process was not fully isolated within each fold.
8. **LIAR classification:** The six-class political statement experiment is a separate task and is not directly comparable to GossipCop binary classification.
9. **Evidence coverage:** The evidence retrieval dataset contains only 39 published fact-check reviews and has uneven topic coverage.
10. **Retrieval evaluation:** The initial retrieval evaluation used five queries and fourteen manually assessed results.
11. **Publisher ratings:** Retrieved ratings represent the original publishers' assessments and are not independently verified by this project.

## 16. Future Improvements

Possible future improvements include:

- Testing on additional misinformation datasets.
- Using article content instead of headlines alone.
- Exploring transformer-based classification models.
- Improving duplicate and near-duplicate detection.
- Using group-aware data splitting.
- Improving model calibration and probability reliability.
- Expanding the published fact-check evidence dataset.
- Increasing the number and diversity of retrieval test queries.
- Improving retrieval ranking and relevance filtering.
- Exploring additional semantic retrieval techniques.
- Adding source credibility analysis.
- Developing a web-based application.
- Integrating classification and evidence retrieval into one user interface.
- Evaluating the system on newer and more diverse news sources.

## 17. Academic Project

Developed as part of graduate-level Computer Science and Data Science coursework at Mercy University.

The project demonstrates practical applications of:

- Machine learning
- Natural Language Processing
- Binary and multi-class classification
- Semantic embeddings
- Hybrid classification
- Model evaluation
- Explainable Artificial Intelligence
- Evidence retrieval
- Information retrieval evaluation

The overall goal is to explore how machine learning classification and published fact-check evidence retrieval can complement each other in a misinformation analysis system.