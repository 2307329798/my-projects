"""Train three classifiers with the same grouped holdout and TF-IDF settings."""
import json
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, auc, confusion_matrix,
    precision_recall_curve, precision_recall_fscore_support, roc_curve,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .data_loader import ROOT
from .preprocess import clean_text, tokenize
from .train import SEED, SIMILARITY, SVC_PARAMS, TFIDF_PARAMS, plt, split_ced

MODELS = {
    "naive_bayes": "MultinomialNB",
    "logistic_regression": "LogisticRegression",
    "linear_svc": "LinearSVC",
}
RESULTS = ROOT / "results"
COMPARISON_PATH = RESULTS / "model_comparison.json"
PREDICTIONS_PATH = RESULTS / "test_predictions.csv"
CLEAN_PATH = ROOT / "data" / "processed" / "ced_clean.csv"
METRIC_LABELS = {
    "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
    "f1": "F1-score", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC",
}


def model_path(key):
    return ROOT / "models" / f"{key}.joblib"


def load_comparison():
    return json.loads(COMPARISON_PATH.read_text(encoding="utf-8"))


def evaluate(key, estimator, train, test):
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            preprocessor=clean_text, tokenizer=tokenize, token_pattern=None, **TFIDF_PARAMS
        )),
        ("classifier", estimator),
    ])
    start = perf_counter()
    pipeline.fit(train.text, train.label)
    training = perf_counter() - start
    start = perf_counter()
    predicted = pipeline.predict(test.text)
    prediction = perf_counter() - start

    if hasattr(pipeline, "decision_function"):
        scores = pipeline.decision_function(test.text)
    else:
        scores = pipeline.predict_proba(test.text)[:, 1]
    fpr, tpr, _ = roc_curve(test.label, scores)
    pr_precision, pr_recall, _ = precision_recall_curve(test.label, scores)
    precision, recall, f1, _ = precision_recall_fscore_support(
        test.label, predicted, average="binary", pos_label=1, zero_division=0,
    )
    file = model_path(key)
    joblib.dump(pipeline, file, compress=3)
    return {
        "key": key, "model": MODELS[key],
        "accuracy": accuracy_score(test.label, predicted),
        "precision": precision, "recall": recall, "f1": f1,
        "roc_auc": auc(fpr, tpr), "pr_auc": auc(pr_recall, pr_precision),
        "confusion_matrix": confusion_matrix(test.label, predicted, labels=[0, 1]).tolist(),
        "train_seconds": training, "predict_seconds": prediction, "model_bytes": file.stat().st_size,
    }, predicted, (fpr, tpr), (pr_recall, pr_precision)


def plot_comparison(models, roc_curves, pr_curves, positive_rate):
    for filename, curves, labels, metric, baseline in (
        ("roc_curve.png", roc_curves, ("False positive rate", "True positive rate"), "roc_auc", ([0, 1], [0, 1])),
        ("pr_curve.png", pr_curves, ("Recall", "Precision"), "pr_auc", ([0, 1], [positive_rate] * 2)),
    ):
        fig, ax = plt.subplots(figsize=(7.4, 4.5), layout="constrained")
        for model, (x, y), color in zip(models, curves, ("#4e73dc", "#007d86", "#6d48a8")):
            ax.plot(x, y, lw=2, color=color, label=f"{model['model']}  ({model[metric]:.3f})")
        ax.plot(*baseline, linestyle="--", color="#8592a6", label="Baseline")
        ax.set(xlabel=labels[0], ylabel=labels[1], xlim=(0, 1), ylim=(0, 1.04))
        ax.grid(alpha=.20)
        ax.legend()
        fig.savefig(RESULTS / filename, dpi=160)
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), layout="constrained")
    maximum = max(max(map(max, row["confusion_matrix"])) for row in models)
    for ax, model in zip(axes, models):
        ConfusionMatrixDisplay(
            np.asarray(model["confusion_matrix"]), display_labels=["Non-rumor", "Rumor"]
        ).plot(ax=ax, cmap="Blues", colorbar=False, values_format="d", im_kw={"vmin": 0, "vmax": maximum})
        ax.set_title(model["model"])
    fig.savefig(RESULTS / "confusion_matrix_comparison.png", dpi=160)
    plt.close(fig)


def main():
    data, summary, train_idx, test_idx = split_ced()
    train, test = data.iloc[train_idx], data.iloc[test_idx]
    for directory in (CLEAN_PATH.parent, RESULTS, model_path("linear_svc").parent):
        directory.mkdir(parents=True, exist_ok=True)
    estimates = (
        ("naive_bayes", MultinomialNB(alpha=1.0)),
        ("logistic_regression", LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)),
        ("linear_svc", LinearSVC(**SVC_PARAMS)),
    )
    models, roc_curves, pr_curves, predictions = [], [], [], []
    for key, estimator in estimates:
        metrics, predicted, roc, pr = evaluate(key, estimator, train, test)
        models.append(metrics)
        roc_curves.append(roc)
        pr_curves.append(pr)
        predictions.append(test[["post_id", "text", "label", "group_id"]].assign(
            model=key, predicted=predicted, text_length=test.text.str.len()
        ))

    data.to_csv(CLEAN_PATH, index=False, encoding="utf-8-sig")
    pd.concat(predictions).to_csv(PREDICTIONS_PATH, index=False, encoding="utf-8-sig")
    pd.DataFrame(models).drop(columns="confusion_matrix").to_csv(
        RESULTS / "model_comparison.csv", index=False, encoding="utf-8-sig"
    )
    plot_comparison(models, roc_curves, pr_curves, float(test.label.mean()))
    comparison = {
        "models": models, "best_model": max(models, key=lambda item: item["f1"])["key"],
        "train_size": len(train), "test_size": len(test), "seed": SEED,
        "similarity_threshold": SIMILARITY, "data_summary": summary,
        "pr_auc_method": "trapezoidal area under the precision-recall curve",
    }
    output = json.dumps(comparison, ensure_ascii=False, indent=2)
    COMPARISON_PATH.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
