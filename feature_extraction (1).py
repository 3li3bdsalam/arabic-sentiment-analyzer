from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from preprocessing import preprocess_dataframe

INPUT_CSV = "arabic_sentiment_raw.csv"
ARTIFACTS_DIR = Path("artifacts")
TEXT_COLUMN = "text"
CLEAN_COLUMN = "cleaned_text"
LABEL_COLUMN = "sentiment"
TEST_SIZE = 0.20
RANDOM_STATE = 42

# Word n-grams capture meaning; character n-grams help with Arabic spelling,
# dialectal forms, attached pronouns, and social-media spelling variations.
TFIDF_PARAMS = {
    "word": TfidfVectorizer(
        analyzer="word", ngram_range=(1, 2), max_features=30000,
        min_df=2, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b",
    ),
    "char": TfidfVectorizer(
        analyzer="char", ngram_range=(2, 5), max_features=60000,
        min_df=2, sublinear_tf=True,
    ),
}
SAMPLE_SENTENCE = "الخدمة كانت ممتازة وسريعة جدا وأنا سعيد بالتجربة"


def build_vectorizer():
    return FeatureUnion([
        ("word_tfidf", TfidfVectorizer(**{
            "ngram_range": (1, 2), "max_features": 30000,
            "min_df": 2, "sublinear_tf": True, "dtype": np.float32,
            "token_pattern": r"(?u)\b\w+\b",
        })),
        ("char_tfidf", TfidfVectorizer(**{
            "analyzer": "char", "ngram_range": (2, 5),
            "max_features": 60000, "min_df": 2, "sublinear_tf": True, "dtype": np.float32,
        })),
    ])


def clean_texts(df):
    # Keep negation words such as لا / لم / لن / ليس: they can reverse sentiment.
    return preprocess_dataframe(
        df, text_column=TEXT_COLUMN, new_column=CLEAN_COLUMN,
        keep_hashtags=True, emoji_mode="remove", remove_stops=False,
    )


def load_and_clean(csv_path):
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    required = {TEXT_COLUMN, LABEL_COLUMN}
    if not required.issubset(df.columns):
        raise ValueError(f"Dataset must contain {sorted(required)}. Found: {list(df.columns)}")
    df = clean_texts(df)
    df[CLEAN_COLUMN] = df[CLEAN_COLUMN].astype("string").str.strip()
    df = df.dropna(subset=[CLEAN_COLUMN, LABEL_COLUMN])
    df = df[(df[CLEAN_COLUMN] != "") & (df[LABEL_COLUMN].astype(str).str.strip() != "")]
    return df.reset_index(drop=True)


def split_and_encode(df):
    X = df[CLEAN_COLUMN].astype(str)
    y = df[LABEL_COLUMN].astype(str)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE,
    )
    encoder = LabelEncoder()
    y_train_enc = encoder.fit_transform(y_train)
    y_test_enc = encoder.transform(y_test)
    return X_train, X_test, y_train_enc, y_test_enc, encoder


def vectorize(X_train, X_test):
    vectorizer = build_vectorizer()
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    return vectorizer, X_train_tfidf, X_test_tfidf


def save_artifacts(vectorizer, encoder, X_train_tfidf, X_test_tfidf, y_train, y_test):
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, ARTIFACTS_DIR / "tfidf_vectorizer.joblib")
    joblib.dump(encoder, ARTIFACTS_DIR / "label_encoder.joblib")
    save_npz(ARTIFACTS_DIR / "X_train_tfidf.npz", X_train_tfidf)
    save_npz(ARTIFACTS_DIR / "X_test_tfidf.npz", X_test_tfidf)
    np.save(ARTIFACTS_DIR / "y_train.npy", y_train)
    np.save(ARTIFACTS_DIR / "y_test.npy", y_test)


def report(vectorizer, encoder, X_train_tfidf, X_test_tfidf):
    print("X_train_tfidf shape:", X_train_tfidf.shape)
    print("X_test_tfidf shape:", X_test_tfidf.shape)
    print("Vocabulary/features:", len(vectorizer.get_feature_names_out()))
    print("Class mapping:", {label: int(i) for i, label in enumerate(encoder.classes_)})


def clean_single_text(text):
    frame = pd.DataFrame({TEXT_COLUMN: [text]})
    frame = clean_texts(frame)
    return str(frame[CLEAN_COLUMN].iloc[0])


def main():
    df = load_and_clean(INPUT_CSV)
    X_train, X_test, y_train, y_test, encoder = split_and_encode(df)
    vectorizer, X_train_tfidf, X_test_tfidf = vectorize(X_train, X_test)
    save_artifacts(vectorizer, encoder, X_train_tfidf, X_test_tfidf, y_train, y_test)
    report(vectorizer, encoder, X_train_tfidf, X_test_tfidf)
    print("Sample cleaned:", clean_single_text(SAMPLE_SENTENCE))


if __name__ == "__main__":
    main()
