# Explainable Hybrid Machine Learning System for Social Media Misinformation Detection

## 1. Project Overview

This project develops an explainable machine learning system that classifies social media-related news headlines as **Real** or **Fake** using natural language processing (NLP) and machine learning techniques.

The project compares multiple approaches, including TF-IDF, MiniLM sentence embeddings, probability averaging, and hybrid XGBoost models.

It also explores explainable AI techniques using SHAP and LIME to better understand model predictions.

An interactive demonstration allows users to enter a headline and receive a prediction with its associated probabilities.

**Important:** This system learns patterns from labeled dataset examples. It is not an independent fact-checking system. A prediction does not establish whether a news headline is factually true or false.

## 2. Project Objectives

The main objectives are:

- Explore and preprocess a misinformation-related news dataset.
- Build a TF-IDF machine learning baseline.
- Build a semantic text classification model using MiniLM embeddings.
- Compare individual models and hybrid approaches.
- Investigate whether combining model predictions improves classification performance.
- Apply SHAP and LIME to explain model behavior.
- Analyze false positive and false negative predictions.
- Develop an interactive headline prediction demonstration.

## 3. Dataset

The project uses a FakeNewsNet-related dataset obtained from Kaggle.

The original dataset contains news-related information from three sources:

- GossipCop
- PolitiFact
- BuzzFeed

### Dataset selection

After examining the original files, the following decisions were made:

- GossipCop was selected for the final experiments.
- PolitiFact fake and real files were exact duplicates and therefore were not treated as separate classes.
- BuzzFeed was excluded from the final experiments.

### Final dataset

After preprocessing and removing duplicate normalized headlines, the final GossipCop dataset contained:

| Category | Number of records |
|---|---:|
| Real | 15,827 |
| Fake | 4,754 |
| **Total** | **20,581** |

The dataset is imbalanced, with approximately 76.9% Real and 23.1% Fake records.

### Dataset access

The dataset is not included in this GitHub repository because of dataset redistribution and licensing considerations.

To reproduce the project:

1. Download the appropriate dataset from Kaggle.
2. Create the `data/raw/` directory.
3. Place the original dataset files inside `data/raw/`.
4. Run the preprocessing notebook.

The processed datasets and train, validation, and test CSV files are also excluded from GitHub.

## 4. Data Preprocessing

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

### Train, validation, and test split

The dataset was divided using stratified sampling:

| Dataset | Records | Percentage |
|---|---:|---:|
| Training | 14,406 | 70% |
| Validation | 3,087 | 15% |
| Testing | 3,088 | 15% |

A random state of 42 was used to support reproducibility.

## 5. Methodology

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

## 6. Model Evaluation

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

### Test confusion matrix

| | Predicted Real | Predicted Fake |
|---|---:|---:|
| Actual Real | 2,005 | 370 |
| Actual Fake | 207 | 506 |

The model correctly classified 2,005 Real headlines and 506 Fake headlines.

The test results show that the model can identify patterns associated with both classes, although some headlines are still incorrectly classified.

## 7. Explainable AI: SHAP and LIME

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

## 8. Error Analysis

The final test evaluation identified 577 incorrect predictions.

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

## 9. Interactive Demonstration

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

## 10. Project Structure

```text
misinformation/
│
├── data/
│   ├── raw/
│   └── processed/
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
│   └── 08_interactive_demo.ipynb
│
├── reports/
│
├── .gitignore
├── README.md
└── requirements.txt
```

**Note:** The `data/` directory is not uploaded to GitHub. It is shown here to explain the local project organization.

## 11. Installation and Usage

### Requirements

- Python 3.10 or later
- Jupyter Notebook or JupyterLab
- Kaggle dataset files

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

### Step 6: Download and prepare the dataset

Download the dataset from Kaggle and place the original CSV files in:

```text
data/raw/
```

Run the notebooks in numerical order, beginning with dataset inspection and preprocessing.

### Step 7: Launch Jupyter

```bash
jupyter lab
```

Open the notebooks in the `notebooks/` directory.

**Important:** The interactive demonstration and model evaluation require the appropriate processed data and saved model files to be available locally.

## 12. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- TF-IDF
- Sentence Transformers
- MiniLM
- Logistic Regression
- XGBoost
- SHAP
- LIME
- Matplotlib
- Seaborn
- Jupyter Notebook
- IPyWidgets

## 13. Limitations

This project has several limitations:

1. **Dataset coverage:** Final experiments use GossipCop only.
2. **Text-only classification:** The system does not analyze article content, images, videos, or external sources.
3. **Not a fact-checker:** Predictions reflect patterns learned from dataset labels and do not verify factual claims.
4. **Dataset imbalance:** The Real class contains substantially more examples than the Fake class.
5. **Generalization:** Performance on other datasets or current social media content may differ.
6. **Data splitting:** Exact normalized duplicate headlines were removed before splitting, but similar non-identical headlines may still occur across splits.
7. **Stacking methodology:** Although classifier predictions were generated out of fold, the TF-IDF vectorizer was fitted on the full training set before fold generation. Therefore, the feature extraction process was not fully isolated within each fold.

## 14. Future Improvements

Possible future improvements include:

- Testing on additional misinformation datasets.
- Using article content instead of headlines alone.
- Exploring transformer-based classification models.
- Improving duplicate and near-duplicate detection.
- Using group-aware data splitting.
- Improving model calibration and probability reliability.
- Adding a source credibility analysis component.
- Developing a web-based application.
- Evaluating the model on newer and more diverse news sources.


## 16. Academic Project

Developed as part of graduate-level Computer Science and Data Science coursework at Mercy University.

The project demonstrates practical applications of machine learning, natural language processing, model evaluation, hybrid classification, and explainable artificial intelligence.