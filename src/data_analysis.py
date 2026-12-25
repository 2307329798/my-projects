import os
from collections import Counter
from pathlib import Path

from PIL import ImageFont
from matplotlib import font_manager
from wordcloud import WordCloud

from .preprocess import tokenize

# Stop words are applied to exploratory charts only.
STOP_WORDS = set("""
的 了 和 是 在 有 与 也 都 就 还 又 很 我 你 他 她 它 我们 你们 他们
及 而 为 于 将 被 对 把 向 从 到 中 上 里 等 一个 一些 这个 那个 这样
这 那 说 会 可 可以 什么 怎么 如果 因为 所以 但是 以及 进行 通过 已经
大家 自己 现在 目前 近日 http https com cn t via
""".split())


def word_frequencies(texts):
    return Counter(
        word.strip() for text in texts for word in tokenize(text)
        if len(word.strip()) > 1 and word.strip().lower() not in STOP_WORDS
        and any("\u4e00" <= char <= "\u9fff" for char in word)
    )


def chinese_font():
    configured = os.environ.get("RUMOR_CJK_FONT")
    if configured:
        path = Path(configured)
        if not path.is_file():
            raise ValueError("RUMOR_CJK_FONT 未指向可读取的字体文件。")
        return str(path)
    for font in font_manager.fontManager.ttflist:
        name = font.name.lower()
        if any(family in name for family in ("noto sans cjk", "source han sans", "yahei", "pingfang", "simhei", "wenquanyi")):
            return font.fname
    for path in (Path("/System/Library/Fonts/PingFang.ttc"), Path("C:/Windows/Fonts/msyh.ttc")):
        if path.is_file():
            return str(path)
    raise ValueError("找不到中文字体。安装 Noto Sans CJK 或设置 RUMOR_CJK_FONT。")


def word_cloud(frequencies):
    font = chinese_font()
    ImageFont.truetype(font, size=16)
    return WordCloud(
        font_path=font, width=840, height=365, background_color="#f0f5ff",
        colormap="Blues", max_words=85, random_state=42, prefer_horizontal=.95,
    ).generate_from_frequencies(frequencies).to_array()
