import json
from pathlib import Path

import pandas as pd

from .preprocess import clean_text

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset" / "Chinese_Rumor_Dataset-master" / "CED_Dataset"


def load_ced(directory=DATASET):
    posts = {path.stem: path for path in (directory / "original-microblog").glob("*.json")}
    labels = {}
    for folder, label in (("non-rumor-repost", 0), ("rumor-repost", 1)):
        for path in (directory / folder).glob("*.json"):
            if path.stem in labels:
                raise ValueError(f"原帖标签冲突：{path.stem}")
            labels[path.stem] = label
    if not posts or posts.keys() != labels.keys() or set(labels.values()) != {0, 1}:
        raise ValueError("原帖与标注文件应一一对应，且必须包含两个类别。")
    rows = []
    for post_id, path in sorted(posts.items()):
        record = json.loads(path.read_text(encoding="utf-8-sig"))
        rows.append((post_id, record.get("text"), labels[post_id]))
    return pd.DataFrame(rows, columns=["post_id", "text", "label"])


def prepare_data(raw):
    data = raw.assign(text=raw["text"].map(clean_text))
    valid = data.loc[data["text"].ne("")]
    conflicts = valid.groupby("text")["label"].transform("nunique").gt(1)
    consistent = valid.loc[~conflicts]
    cleaned = consistent.drop_duplicates("text").reset_index(drop=True)
    summary = {
        "raw_counts": raw["label"].value_counts().sort_index().to_dict(),
        "raw_null_text": int(raw["text"].isna().sum()),
        "raw_repeated_text": int(raw["text"].dropna().duplicated().sum()),
        "empty_removed": len(data) - len(valid),
        "conflicts_removed": int(conflicts.sum()),
        "duplicates_removed": len(consistent) - len(cleaned),
        "clean_counts": cleaned["label"].value_counts().sort_index().to_dict(),
    }
    return cleaned, summary
