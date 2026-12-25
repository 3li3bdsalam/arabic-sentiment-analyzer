
import argparse
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.sparse import load_npz
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

ARTIFACTS_DIR = Path("artifacts")
MODELS_DIR = ARTIFACTS_DIR / "models"
OUTPUT_DIR = Path("evaluation_results")


def load_test_data(artifacts_dir):
    X_test = load_npz(artifacts_dir / "X_test_tfidf.npz")
    y_test = np.load(artifacts_dir / "y_test.npy")
    encoder = joblib.load(artifacts_dir / "label_encoder.joblib")
    return X_test, y_test, encoder


def train_baselines(artifacts_dir, models_dir):
    """Fallback: train simple baselines if no trained models were provided."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.svm import LinearSVC

    print("No saved models found -> training baseline models from the train split.")
    X_train = load_npz(artifacts_dir / "X_train_tfidf.npz")
    y_train = np.load(artifacts_dir / "y_train.npy")
    baselines = {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "LinearSVC": LinearSVC(class_weight="balanced"),
        "MultinomialNB": MultinomialNB(),
    }
    models_dir.mkdir(parents=True, exist_ok=True)
    for name, model in baselines.items():
        model.fit(X_train, y_train)
        joblib.dump(model, models_dir / f"{name}.joblib")
    return baselines


def load_models(artifacts_dir, models_dir):
    files = sorted(models_dir.glob("*.joblib")) + sorted(models_dir.glob("*.pkl"))
    if not files:
        return train_baselines(artifacts_dir, models_dir)
    return {f.stem: joblib.load(f) for f in files}

def evaluate_model(name, model, X_test, y_test, class_names, out_dir):
    y_pred = model.predict(X_test)
    labels = np.arange(len(class_names))

    acc = accuracy_score(y_test, y_pred)
    p_mac, r_mac, f_mac, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )
    p_w, r_w, f_w, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )

    report_txt = classification_report(
        y_test, y_pred, labels=labels, target_names=class_names, digits=4, zero_division=0
    )
    report_dict = classification_report(
        y_test, y_pred, labels=labels, target_names=class_names,
        output_dict=True, zero_division=0,
    )
    (out_dir / f"classification_report_{name}.txt").write_text(report_txt, encoding="utf-8")
    pd.DataFrame(report_dict).T.to_csv(
        out_dir / f"classification_report_{name}.csv", encoding="utf-8-sig"
    )

    cm = confusion_matrix(y_test, y_pred, labels=labels)
    plot_confusion_matrix(cm, class_names, name, out_dir)

    print(f"\n===== {name} =====")
    print(f"Accuracy: {acc:.4f} | Macro-F1: {f_mac:.4f} | Weighted-F1: {f_w:.4f}")
    print(report_txt)
    print("Confusion matrix (rows = true, cols = predicted):")
    print(pd.DataFrame(cm, index=class_names, columns=class_names))

    return {
        "model": name,
        "accuracy": acc,
        "precision_macro": p_mac,
        "recall_macro": r_mac,
        "f1_macro": f_mac,
        "precision_weighted": p_w,
        "recall_weighted": r_w,
        "f1_weighted": f_w,
    }, cm, report_txt


def plot_confusion_matrix(cm, class_names, model_name, out_dir):
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=class_names, yticklabels=class_names, ax=axes[0])
    axes[0].set_title("Counts")
    sns.heatmap(cm_norm, annot=True, fmt=".1%", cmap="Blues", cbar=False,
                xticklabels=class_names, yticklabels=class_names, ax=axes[1])
    axes[1].set_title("Normalized (per true class)")
    for ax in axes:
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    fig.suptitle(f"Confusion Matrix - {model_name}")
    fig.tight_layout()
    fig.savefig(out_dir / f"confusion_matrix_{model_name}.png", dpi=150)
    plt.close(fig)


def plot_comparison(summary, out_dir):
    cols = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    melted = summary.melt(id_vars="model", value_vars=cols, var_name="metric", value_name="score")
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=melted, x="model", y="score", hue="metric", ax=ax)
    ax.set_ylim(0, 1)
    ax.set_title("Model Comparison")
    ax.set_xlabel("")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_dir / "model_comparison.png", dpi=150)
    plt.close(fig)


def per_class_analysis(cm, class_names):
    """Short written analysis of the best model: weakest class + most common confusion."""
    recall = cm.diagonal() / cm.sum(axis=1).clip(min=1)
    weakest = int(np.argmin(recall))
    off = cm.copy()
    np.fill_diagonal(off, 0)
    i, j = np.unravel_index(np.argmax(off), off.shape)
    lines = [
        f"- Weakest class by recall: '{class_names[weakest]}' ({recall[weakest]:.1%}).",
        f"- Most frequent confusion: true '{class_names[i]}' predicted as "
        f"'{class_names[j]}' ({off[i, j]} samples).",
    ]
    support = cm.sum(axis=1)
    ratio = support.max() / max(support.min(), 1)
    if ratio > 1.5:
        lines.append(
            f"- Class imbalance (largest/smallest = {ratio:.1f}x): rely on macro-F1, "
            "not accuracy alone."
        )
    return "\n".join(lines)

def main():
    parser = argparse.ArgumentParser(description="Evaluate sentiment models")
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--models-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    models_dir = args.models_dir or args.artifacts_dir / "models"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    X_test, y_test, encoder = load_test_data(args.artifacts_dir)
    class_names = [str(c) for c in encoder.classes_]
    models = load_models(args.artifacts_dir, models_dir)

    rows, cms, reports = [], {}, {}
    for name, model in models.items():
        row, cm, rep = evaluate_model(name, model, X_test, y_test, class_names, args.output_dir)
        rows.append(row)
        cms[name], reports[name] = cm, rep

    summary = pd.DataFrame(rows).sort_values("f1_macro", ascending=False).reset_index(drop=True)
    summary.to_csv(args.output_dir / "metrics_summary.csv", index=False, encoding="utf-8-sig")
    plot_comparison(summary, args.output_dir)

    best = summary.loc[0, "model"]
    report = [
        "MODEL EVALUATION REPORT",
        "=" * 60,
        f"Test samples: {len(y_test)} | Classes: {class_names}",
        "",
        summary.round(4).to_string(index=False),
        "",
        f"Best model (by macro-F1): {best}",
        "",
        reports[best],
        "Analysis of best model:",
        per_class_analysis(cms[best], class_names),
    ]
    (args.output_dir / "evaluation_report.txt").write_text("\n".join(report), encoding="utf-8")
    print("\n" + "=" * 60)
    print(summary.round(4).to_string(index=False))
    print(f"\nBest model (macro-F1): {best}")
    print(f"Results saved to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
