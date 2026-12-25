import os
import re
import warnings
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

warnings.filterwarnings("ignore")

DATASET_PATH = "4_5820931827233203522.parquet"

TEXT_COLUMN = None      
LABEL_COLUMN = None     

TEST_SIZE = 0.20
RANDOM_STATE = 42
MODEL_PATH = "logistic_regression_sentiment_model.joblib"

def load_dataset(path):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Put the Parquet file in the same folder as this script, "
            "or update DATASET_PATH."
        )

    data = pd.read_parquet(path)
    print("\nDataset loaded successfully.")
    print("Dataset shape:", data.shape)
    print("\nAvailable columns:")
    print(data.columns.tolist())
    return data

def detect_columns(data):
    text_candidates = [
        "text", "tweet", "content", "comment", "post",
        "review", "sentence", "clean_text", "processed_text",
        "النص", "التعليق", "التغريدة"
    ]
    label_candidates = [
        "sentiment", "label", "class", "target", "category",
        "polarity", "التصنيف", "المشاعر"
    ]

    lower_to_original = {str(c).lower(): c for c in data.columns}

    text_col = TEXT_COLUMN
    label_col = LABEL_COLUMN

    if text_col is None:
        for name in text_candidates:
            if name in lower_to_original:
                text_col = lower_to_original[name]
                break

    if label_col is None:
        for name in label_candidates:
            if name in lower_to_original:
                candidate = lower_to_original[name]
                if candidate != text_col:
                    label_col = candidate
                    break

    object_cols = [
        c for c in data.columns
        if pd.api.types.is_object_dtype(data[c])
        or pd.api.types.is_string_dtype(data[c])
    ]

    if text_col is None:
        possible_text = [
            c for c in object_cols
            if data[c].dropna().astype(str).str.len().mean() > 15
        ]
        if possible_text:
            text_col = possible_text[0]

    if label_col is None:
        possible_labels = []
        for c in data.columns:
            if c == text_col:
                continue
            n_unique = data[c].nunique(dropna=True)
            if 2 <= n_unique <= 20:
                possible_labels.append(c)
        if possible_labels:
            label_col = possible_labels[0]

    if text_col is None or label_col is None:
        raise ValueError(
            "Could not detect the text and label columns automatically.\n"
            "Set TEXT_COLUMN and LABEL_COLUMN at the top of this script "
            "using the exact column names printed above."
        )

    print(f"\nSelected text column:  {text_col}")
    print(f"Selected label column: {label_col}")
    return text_col, label_col

def prepare_data(data, text_col, label_col):
    df = data[[text_col, label_col]].copy()
    df = df.dropna(subset=[text_col, label_col])

    df[text_col] = df[text_col].astype(str).str.strip()
    df[label_col] = df[label_col].astype(str).str.strip()

    df = df[(df[text_col] != "") & (df[label_col] != "")]
    df = df.drop_duplicates(subset=[text_col, label_col])

    if df[label_col].nunique() < 2:
        raise ValueError("The target column must contain at least two classes.")

    print("\nClass distribution:")
    print(df[label_col].value_counts())

    return df

def split_data(df, text_col, label_col):
    X = df[text_col]
    y = df[label_col]

    counts = y.value_counts()
    stratify = y if counts.min() >= 2 else None

    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=stratify,
    )

def build_model():
    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 2),
                max_features=50000,
                min_df=1,
                sublinear_tf=True,
                strip_accents=None,
                token_pattern=r"(?u)\b\w+\b",
            ),
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
        ),
    ])
    return model

def train_model(model, X_train, y_train):
    print("\nTraining Logistic Regression model...")
    model.fit(X_train, y_train)
    print("Training completed.")
    return model

def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    print("\n========== MODEL EVALUATION ==========")
    print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")

    print("\nClassification Report:")
    print(classification_report(y_test, predictions, zero_division=0))

    labels = model.named_steps["classifier"].classes_
    cm = confusion_matrix(y_test, predictions, labels=labels)

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
    )
    plt.title("Logistic Regression - Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()
    plt.savefig("logistic_regression_confusion_matrix.png", dpi=300)
    plt.show()

    return accuracy

def save_model(model, path):
    joblib.dump(model, path)
    print(f"\nModel saved successfully as: {path}")

def predict_sentiment(model, text):
    prediction = model.predict([text])[0]
    probabilities = model.predict_proba([text])[0]
    classes = model.named_steps["classifier"].classes_

    confidence = dict(zip(classes, probabilities))
    print("\nText:", text)
    print("Predicted sentiment:", prediction)
    print("Class probabilities:")
    for label, probability in confidence.items():
        print(f"  {label}: {probability:.4f}")

    return prediction

def main():
    data = load_dataset(DATASET_PATH)

    text_col, label_col = detect_columns(data)
    df = prepare_data(data, text_col, label_col)

    X_train, X_test, y_train, y_test = split_data(
        df, text_col, label_col
    )

    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))

    model = build_model()
    model = train_model(model, X_train, y_train)

    evaluate_model(model, X_test, y_test)
    save_model(model, MODEL_PATH)

    example_text = "الخدمة ممتازة والتجربة رائعة"
    predict_sentiment(model, example_text)


if __name__ == "__main__":
    main()
