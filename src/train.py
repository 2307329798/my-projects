import json

import joblib
import matplotlib
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .data_loader import ROOT, load_ced, prepare_data
from .preprocess import clean_text, tokenize

matplotlib.use("Agg")
from matplotlib import pyplot as plt

SEED = 42
SIMILARITY = 0.80
TFIDF_PARAMS = dict(max_features=10000, ngram_range=(1, 2), min_df=2, max_df=0.95)
SVC_PARAMS = dict(C=1.0, dual="auto", random_state=SEED, max_iter=5000)


def near_duplicate_groups(texts):
    normalized = ["".join(c for c in text.lower() if c.isalnum()) for text in texts]
    vectors = HashingVectorizer(
        analyzer="char", ngram_range=(2, 3), n_features=2**20,
        binary=True, alternate_sign=False,
    ).transform(normalized)
    parents = list(range(len(texts)))

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    # Only keep a block of pairwise similarities in memory.
    first_seen = {}
    for index, text in enumerate(normalized):
        first_index = first_seen.setdefault(text, index)
        parents[index] = find(first_index)
    for start in range(0, len(texts), 256):
        block = (vectors[start:start + 256] @ vectors.T).tocoo()
        for row, col in zip(block.row[block.data >= SIMILARITY],
                            block.col[block.data >= SIMILARITY]):
            if start + row < col:
                parents[find(col)] = find(start + row)
    return np.array([find(index) for index in range(len(texts))])


def split_ced():
    data, summary = prepare_data(load_ced())
    groups = near_duplicate_groups(data["text"])
    splits = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    # Pick the fold closest to a 20% holdout for both classes, before fitting.
    totals = np.bincount(data["label"], minlength=2)
    train_idx, test_idx = min(
        splits.split(data, data["label"], groups),
        key=lambda split: np.abs(
            np.bincount(data.iloc[split[1]]["label"], minlength=2) - totals / 5
        ).sum(),
    )
    assert not set(groups[train_idx]).intersection(groups[test_idx])
    data["group_id"] = groups
    data["split"] = "train"
    data.loc[test_idx, "split"] = "test"
    return data, summary, train_idx, test_idx


def main():
    data, summary, train_idx, test_idx = split_ced()
    groups = data["group_id"].to_numpy()
    train, test = data.iloc[train_idx], data.iloc[test_idx]
    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            preprocessor=clean_text, tokenizer=tokenize, token_pattern=None, **TFIDF_PARAMS
        )),
        ("svm", LinearSVC(**SVC_PARAMS)),
    ])
    model.fit(train["text"], train["label"])
    predicted = model.predict(test["text"])
    matrix = confusion_matrix(test["label"], predicted, labels=[0, 1])
    precision, recall, f1, _ = precision_recall_fscore_support(
        test["label"], predicted, average="binary", pos_label=1, zero_division=0
    )
    metrics = {
        "accuracy": accuracy_score(test["label"], predicted),
        "precision": precision, "recall": recall, "f1": f1,
        "confusion_matrix": matrix.tolist(),
        "train_size": len(train), "test_size": len(test),
        "train_counts": train["label"].value_counts().sort_index().to_dict(),
        "test_counts": test["label"].value_counts().sort_index().to_dict(),
        "random_seed": SEED, "similarity_threshold": SIMILARITY,
        "group_count": int(np.unique(groups).size),
        "non_singleton_groups": int((np.unique(groups, return_counts=True)[1] > 1).sum()),
        "tfidf": TFIDF_PARAMS, "linear_svc": SVC_PARAMS,
        "vocabulary_size": len(model["tfidf"].vocabulary_),
        "data_summary": summary,
    }
    processed = ROOT / "data" / "processed"
    models, results = ROOT / "models", ROOT / "results"
    for directory in (processed, models, results):
        directory.mkdir(parents=True, exist_ok=True)
    data.to_csv(processed / "ced_clean.csv", index=False, encoding="utf-8-sig")
    joblib.dump(model, models / "rumor_pipeline.joblib", compress=3)
    chart = ConfusionMatrixDisplay(matrix, display_labels=["0  Non-rumor", "1  Rumor"])
    chart.plot(cmap="Blues", values_format="d", colorbar=False)
    chart.ax_.set_title("CED held-out test set")
    chart.figure_.tight_layout()
    chart.figure_.savefig(results / "confusion_matrix.png", dpi=160)
    plt.close(chart.figure_)
    output = json.dumps(metrics, ensure_ascii=False, indent=2)
    (results / "metrics.json").write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
