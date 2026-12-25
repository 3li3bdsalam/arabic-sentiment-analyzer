import argparse
import importlib.util
import os
import sys
from pathlib import Path

import joblib
import pandas as pd
from scipy.sparse import load_npz

PROJECT_DIR = Path(__file__).resolve().parent


def load_module(module_name, file_name):
    spec = importlib.util.spec_from_file_location(module_name, PROJECT_DIR / file_name)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {file_name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def prepare_raw_dataset(input_file="arabic_sentiment_raw.csv"):
    """Load CSV/Parquet, standardize common column names, and save canonical CSV."""
    input_path = Path(input_file)
    if not input_path.is_absolute():
        input_path = PROJECT_DIR / input_path
    if not input_path.exists():
        raise FileNotFoundError(f"Dataset not found: {input_path}")

    suffix = input_path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(input_path, encoding="utf-8-sig")
    elif suffix in {".parquet", ".pq"}:
        df = pd.read_parquet(input_path)
    else:
        raise ValueError("Supported dataset formats are CSV and Parquet.")

    normalized = {str(c).strip().lower(): c for c in df.columns}
    aliases = {
        "text": ["text", "tweet_text", "tweet", "content", "post", "comment", "النص", "التغريدة"],
        "sentiment": ["sentiment", "sentiment_label", "label", "class", "target", "التصنيف", "المشاعر"],
        "confidence": ["confidence", "sentiment_label_confidence", "label_confidence"],
    }
    selected = {}
    for target, candidates in aliases.items():
        for candidate in candidates:
            if candidate in normalized:
                selected[target] = normalized[candidate]
                break

    if "text" not in selected or "sentiment" not in selected:
        raise ValueError(
            "Could not identify the text and sentiment columns. "
            f"Available columns: {list(df.columns)}"
        )

    keep = [selected["text"], selected["sentiment"]]
    if "confidence" in selected:
        keep.append(selected["confidence"])
    df = df[keep].copy()
    rename = {selected["text"]: "text", selected["sentiment"]: "sentiment"}
    if "confidence" in selected:
        rename[selected["confidence"]] = "confidence"
    df.rename(columns=rename, inplace=True)
    if "confidence" not in df.columns:
        df["confidence"] = 1.0

    df = df.dropna(subset=["text", "sentiment"])
    df["text"] = df["text"].astype(str).str.strip()
    df["sentiment"] = df["sentiment"].astype(str).str.strip().str.title()
    df = df[(df["text"] != "") & (df["sentiment"] != "")]
    df = df.drop_duplicates(subset=["text", "sentiment"]).reset_index(drop=True)

    if df["sentiment"].nunique() < 2:
        raise ValueError("The sentiment column must contain at least two classes.")

    output_path = PROJECT_DIR / "arabic_sentiment_raw.csv"
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print("Dataset shape:", df.shape)
    print("Sentiment distribution:\n", df["sentiment"].value_counts())
    print("Saved canonical dataset:", output_path)
    return df


def extract_features():
    load_module("preprocessing", "arabic_preprocessing.py")
    feature_module = load_module("feature_extraction", "feature_extraction (1).py")
    feature_module.main()
    return feature_module


def train_models():
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import MultinomialNB

    artifacts_dir = PROJECT_DIR / "artifacts"
    models_dir = artifacts_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    x_train = load_npz(artifacts_dir / "X_train_tfidf.npz")
    import numpy as np
    y_train = np.load(artifacts_dir / "y_train.npy")

    # Keep the two course models and train them on the exact same TF-IDF features.
    naive_bayes = MultinomialNB(alpha=0.5)
    naive_bayes.fit(x_train, y_train)
    joblib.dump(naive_bayes, models_dir / "MultinomialNB.joblib")

    logistic_regression = LogisticRegression(
        max_iter=1500,
        class_weight="balanced",
        C=1.0,
        random_state=42,
    )
    logistic_regression.fit(x_train, y_train)
    joblib.dump(logistic_regression, models_dir / "LogisticRegression.joblib")

    print("Both models trained and saved in:", models_dir)


def evaluate_models():
    evaluation = load_module("model_evaluation", "model_evaluation.py")
    original_argv = sys.argv
    sys.argv = [
        "main.py",
        "--artifacts-dir", str(PROJECT_DIR / "artifacts"),
        "--output-dir", str(PROJECT_DIR / "evaluation_results"),
    ]
    try:
        evaluation.main()
    finally:
        sys.argv = original_argv


def main():
    os.chdir(PROJECT_DIR)
    parser = argparse.ArgumentParser(description="Arabic sentiment-analysis pipeline.")
    parser.add_argument("--input", default="arabic_sentiment_raw.csv",
                        help="Input CSV or Parquet dataset.")
    args = parser.parse_args()
    prepare_raw_dataset(args.input)
    extract_features()
    train_models()
    evaluate_models()


if __name__ == "__main__":
    main()
