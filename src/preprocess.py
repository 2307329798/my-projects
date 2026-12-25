import html
import re
import unicodedata

import jieba


def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", html.unescape(text))
    text = "".join(
        " " if unicodedata.category(char) == "Cc" else char
        for char in text
        if unicodedata.category(char) != "Cf"
    )
    text = " ".join(text.split())
    return text if any(char.isalnum() for char in text) else ""


def tokenize(text):
    return [word for word in jieba.cut(text) if any(char.isalnum() for char in word)]
