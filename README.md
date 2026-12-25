# 💬 Arabic Social Media Sentiment Analyzer

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-TF--IDF%20%7C%20NB%20%7C%20LR-F7931E)

**Faculty:** Artificial Intelligence, Menoufia University  
**Course:** Natural Language Processing (NLP)  
**Team Size:** 7 Members  

---

## Overview
An end-to-end Arabic social media sentiment analysis pipeline that preprocesses noisy Arabic text, extracts hybrid **Word + Character TF-IDF** features, compares **Multinomial Naive Bayes** and **Logistic Regression** on identical test splits, and deploys the system in an interactive **Streamlit** web application with a retrieval-based FAQ assistant.

---

## System Pipeline

```text
Raw Dataset (CSV / Parquet)
   --> main.py: prepare_raw_dataset()        --> arabic_sentiment_raw.csv
   --> arabic_preprocessing.py               --> Normalized Arabic text (negations preserved)
   --> feature_extraction (1).py             --> FeatureUnion (Word + Char TF-IDF) --> artifacts/
   --> main.py: train_models()               --> MultinomialNB & LogisticRegression --> artifacts/models/
   --> model_evaluation.py                   --> Metrics, Reports & Confusion Matrices --> evaluation_results/
   --> streamlit_app.py                      --> 4-Tab Web UI (Predict, Evaluate, FAQ Chat, Retrain)
```

---

## Experimental Results

Both models were trained and evaluated on the exact same stratified 80/20 split and shared Word (1–2 grams, 30K) + Character (2–5 grams, 60K) TF-IDF feature matrix:

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LogisticRegression** | **78.45%** | **77.44%** | **77.18%** | **77.29%** | **78.41%** |
| **MultinomialNB** | 76.49% | 75.96% | 74.36% | 74.83% | 76.17% |

---

## Project Structure

| File | Description |
| :--- | :--- |
| `arabic_sentiment_raw.csv` | Standardized Arabic sentiment dataset |
| `arabic_preprocessing.py` | Arabic text cleaning, normalization, tokenization, emoji/hashtag handling |
| `arabic_stopwords.txt` | Arabic stopwords list |
| `feature_extraction (1).py` | Word + Char TF-IDF `FeatureUnion`, stratified split, label encoding, artifact export |
| `naive_bayes_model.py` | Standalone `MultinomialNB` training script |
| `logistic_regression_model(1).py` | Standalone `LogisticRegression` training script |
| `model_evaluation.py` | Metrics computation, confusion matrices, comparison bar charts, error analysis |
| `main.py` | End-to-end CLI pipeline orchestrator |
| `streamlit_app.py` | 4-tab Streamlit GUI (Sentiment Analysis, Evaluation, Project Assistant, Model Training) |

---

## Quick Start (Windows / Python 3.12)

```powershell
# 1. Create and activate virtual environment
python -m venv venv
.\venv\Scripts\activate

# 2. Install dependencies
python -m pip install -r requirements.txt

# 3. Run the full training & evaluation pipeline
python main.py

# 4. Launch the Streamlit web app
python -m streamlit run streamlit_app.py
```

---

## Team Roles

| # | Member Name | Role | Main File(s) |
| :---: | :--- | :--- | :--- |
| 1 | **Abdelrahman Adel** | Dataset Collection | `arabic_sentiment_raw.csv`, `main.py` |
| 2 | **Fouad Ayman** | Arabic Text Preprocessing | `arabic_preprocessing.py`, `arabic_stopwords.txt` |
| 3 | **Ali Mohamed Abdelsalam** | Feature Extraction | `feature_extraction (1).py` |
| 4 | **Ahmed Eid** | Naive Bayes Model | `naive_bayes_model.py` |
| 5 | **Ismail Naeem** | Logistic Regression Model | `logistic_regression_model(1).py` |
| 6 | **Ahmed El-Husseiny** | Model Evaluation & Analysis | `model_evaluation.py` |
| 7 | **Abdullah Hesham** | GUI | `streamlit_app.py` |
