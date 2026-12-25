
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import load_npz
from sklearn.metrics import accuracy_score
from sklearn.naive_bayes import MultinomialNB

ARTIFACTS_DIR = Path("artifacts")
MODELS_DIR = ARTIFACTS_DIR / "models"


if not ARTIFACTS_DIR.exists():
    raise SystemExit("artifacts folder not found, run the feature extraction step first")

x_train_vector = load_npz(ARTIFACTS_DIR / "X_train_tfidf.npz")
y_train = np.load(ARTIFACTS_DIR / "y_train.npy")
x_test_vector = load_npz(ARTIFACTS_DIR / "X_test_tfidf.npz")
y_test = np.load(ARTIFACTS_DIR / "y_test.npy")

print("X_train shape:", x_train_vector.shape)
print("X_test shape :", x_test_vector.shape)

multi_clf = MultinomialNB(alpha=0.5)
multi_clf.fit(x_train_vector, y_train)

predict_NB = multi_clf.predict(x_test_vector)

print("Naive Bayes - Accuracy: \n\n", accuracy_score(y_test, predict_NB))


MODELS_DIR.mkdir(parents=True, exist_ok=True)
joblib.dump(multi_clf, MODELS_DIR / "MultinomialNB.joblib")
print("Model saved in:", MODELS_DIR / "MultinomialNB.joblib")
