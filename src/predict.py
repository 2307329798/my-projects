import csv
import io

import joblib
import pandas as pd

from .data_loader import ROOT
from .preprocess import clean_text

MODEL_PATH = ROOT / "models" / "rumor_pipeline.joblib"
LABELS = {0: "非谣言", 1: "谣言"}


def load_model(path=MODEL_PATH):
    return joblib.load(path)


def predict_text(model, text):
    if not clean_text(text):
        raise ValueError("请输入包含文字或数字的有效文本。")
    return LABELS[int(model.predict([text])[0])]


def read_csv(content):
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            text = content.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("请上传 UTF-8 或 GB18030 编码的 CSV 文件。")
    if "\x00" in text:
        raise ValueError("文件含有无效字符，请重新导出 CSV。")
    try:
        reader = csv.reader(io.StringIO(text, newline=""), strict=True)
        headers = [header.strip() for header in next(reader, [])]
        if "text" not in headers:
            raise ValueError("CSV 必须包含 text 列。")
        if len(headers) != len(set(headers)) or not all(headers):
            raise ValueError("CSV 列名必须非空且唯一。")
        rows = []
        for row in reader:
            if not row:
                continue
            if len(row) != len(headers):
                raise ValueError(f"CSV 第 {reader.line_num} 行的列数与表头不一致。")
            rows.append(row)
    except csv.Error as exc:
        raise ValueError("CSV 格式无效，请检查引号及分隔符。") from exc
    if not rows:
        raise ValueError("CSV 中没有数据行。")
    return pd.DataFrame(rows, columns=headers)


def predict_batch(model, frame):
    if "text" not in frame:
        raise ValueError("CSV 必须包含 text 列。")
    result = frame.copy()
    valid = result["text"].map(lambda text: bool(clean_text(text)))
    column = "预测类别"
    suffix = 2
    while column in result:
        column = f"预测类别_{suffix}"
        suffix += 1
    result[column] = "未识别（空白或无效文本）"
    if valid.any():
        result.loc[valid, column] = [
            LABELS[int(label)] for label in model.predict(result.loc[valid, "text"])
        ]
    return result


def export_csv(frame):
    # Keep spreadsheet programs from treating user-provided values as formulas.
    safe = frame.map(escape_formula).rename(columns=escape_formula)
    return safe.to_csv(index=False).encode("utf-8-sig")


def escape_formula(value):
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def feature_contributions(model, text, limit=8):
    """Per-document contributions to a linear classifier's signed score."""
    classifier = model.steps[-1][1]
    if not hasattr(classifier, "decision_function") or not hasattr(classifier, "coef_"):
        return []
    vectorizer = model["tfidf"]
    vector = vectorizer.transform([text]).tocsr()
    names = vectorizer.get_feature_names_out()
    contributions = [
        (str(names[index]), float(weight * classifier.coef_[0, index]))
        for index, weight in zip(vector.indices, vector.data)
    ]
    return sorted(contributions, key=lambda item: abs(item[1]), reverse=True)[:limit]
