import json
from datetime import date, timedelta
from sqlite3 import Error as DatabaseError

import altair as alt
import pandas as pd
import streamlit as st

from src.data_analysis import word_cloud, word_frequencies
from src.data_loader import DATASET, ROOT
from src.database import history, recent_activity, save_predictions
from src.model_comparison import (
    CLEAN_PATH, COMPARISON_PATH, METRIC_LABELS, MODELS, PREDICTIONS_PATH, RESULTS,
    load_comparison, model_path,
)
from src.predict import LABELS, export_csv, feature_contributions, load_model, predict_batch, predict_text, read_csv
from src.preprocess import clean_text

NOTICE = "本系统基于文本内容进行机器学习分类，预测结果仅供参考，不代表事实核查结论。"
CREDITS = {"开发者": "待填写", "学校": "待填写", "学院／专业": "待填写", "指导教师": "待填写"}
EXAMPLE = "今天下午图书馆发布了寒假开放时间。"
RECOGNITION_MODEL = "linear_svc"
PAGES = ("系统首页", "谣言识别", "数据分析")
COLORS = ["#386ec4", "#217e82", "#8058a5"]
CATEGORY = alt.Scale(domain=["非谣言", "谣言"], range=["#386ec4", "#217e82"])
HISTORY_LABELS = {
    "id": "编号", "text": "原始文本", "prediction": "预测类别", "model": "模型名称",
    "recognized_at": "识别时间", "mode": "识别方式",
}

st.set_page_config(page_title="涉网谣言识别系统", layout="wide", initial_sidebar_state="expanded")
st.html(f"<style>{(ROOT / 'ui.css').read_text(encoding='utf-8')}</style>")


@st.cache_data
def cached_comparison(modified_at):
    return load_comparison()


@st.cache_data
def cached_csv(path, modified_at):
    return pd.read_csv(path, keep_default_na=False)


@st.cache_resource
def cached_model(path, modified_at):
    return load_model(path)


def artifact(path):
    return cached_csv(path, path.stat().st_mtime_ns)


def load_selected(key):
    path = model_path(key)
    return cached_model(path, path.stat().st_mtime_ns)


def model_picker(label, key, default):
    return st.selectbox(
        label, list(MODELS), index=list(MODELS).index(default), format_func=MODELS.get, key=key
    )


def title(name, subtitle):
    st.title(name)
    st.caption(subtitle)


def card_metrics(entries):
    with st.container(border=True):
        for column, (label, value) in zip(st.columns(len(entries)), entries):
            column.metric(label, value)


def show_chart(chart):
    st.altair_chart(chart, width="stretch")


def comparison_chart(models, keys):
    data = pd.DataFrame(models).melt(
        id_vars="model", value_vars=keys, var_name="metric", value_name="score"
    )
    data["指标"] = data["metric"].map(METRIC_LABELS)
    return alt.Chart(data).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=alt.X("指标:N", sort=[METRIC_LABELS[k] for k in keys], title=None, axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("model:N", sort=list(MODELS.values())),
        y=alt.Y("score:Q", title="得分", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("model:N", title="模型", scale=alt.Scale(domain=list(MODELS.values()), range=COLORS), legend=alt.Legend(orient="bottom")),
        tooltip=[alt.Tooltip("model:N", title="模型"), "指标:N", alt.Tooltip("score:Q", title="得分", format=".4f")],
    ).properties(height=235)


def distribution(counts, donut=False):
    frame = pd.DataFrame({"类别": ["非谣言", "谣言"], "样本数": [counts["0"], counts["1"]]})
    frame["占比"] = frame["样本数"] / frame["样本数"].sum()
    base = alt.Chart(frame).encode(
        color=alt.Color("类别:N", scale=CATEGORY),
        tooltip=["类别:N", "样本数:Q", alt.Tooltip("占比:Q", format=".2%")],
    )
    if donut:
        return base.mark_arc(innerRadius=54, padAngle=.04).encode(theta="样本数:Q").properties(height=217)
    return base.mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
        x=alt.X("类别:N", title=None), y=alt.Y("样本数:Q", title="样本数（条）")
    ).properties(height=217)


def dashboard(comparison):
    title("系统首页", "CED 样本、留出集表现与近期识别活动")
    counts = comparison["data_summary"]["clean_counts"]
    models = comparison["models"]
    best = next(item for item in models if item["key"] == comparison["best_model"])
    card_metrics([
        ("有效样本", f"{sum(counts.values()):,}"),
        ("谣言样本", f"{counts['1']:,}"),
        ("非谣言样本", f"{counts['0']:,}"),
        ("测试集 F1 最高", best["model"]),
        ("该模型 F1-score", f"{best['f1']:.2%}"),
    ])
    distribution_area, model_area = st.columns([1, 1.78], gap="medium")
    with distribution_area, st.container(border=True):
        st.subheader("样本分布")
        show_chart(distribution(counts, donut=True))
    with model_area, st.container(border=True):
        st.subheader("模型性能对比")
        show_chart(comparison_chart(models, ["accuracy", "precision", "recall", "f1"]))
    activity, evaluation = st.columns([1.2, 1], gap="medium")
    with activity, st.container(border=True):
        st.subheader("最近 7 天识别")
        start = date.today() - timedelta(days=6)
        recent = recent_activity(start.isoformat())
        timeline = pd.DataFrame({"day": pd.date_range(start, periods=7).strftime("%Y-%m-%d")})
        timeline = timeline.merge(recent, how="left", on="day")
        timeline["total"] = pd.to_numeric(timeline["total"]).fillna(0).astype(int)
        show_chart(alt.Chart(timeline).mark_bar(color=COLORS[0], cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
            x=alt.X("day:O", title="本地日期", axis=alt.Axis(labelAngle=-25)),
            y=alt.Y("total:Q", title="识别条数", axis=alt.Axis(tickMinStep=1, format="d"), scale=alt.Scale(domain=[0, max(1, float(timeline.total.max()))])),
            tooltip=[alt.Tooltip("day:O", title="日期"), alt.Tooltip("total:Q", title="条数", format="d")],
        ).properties(height=155))
    with evaluation, st.container(border=True):
        st.subheader("留出集指标")
        st.caption(f"{best['model']} · 训练 {comparison['train_size']:,} 条，测试 {comparison['test_size']:,} 条")
        score_table = pd.DataFrame(
            [(METRIC_LABELS[key], best[key]) for key in METRIC_LABELS], columns=["指标", "得分"]
        )
        st.dataframe(score_table, hide_index=True, height=220,
                     column_config={"得分": st.column_config.NumberColumn(format="%.4f")})
    with st.expander("系统说明与开发者信息"):
        st.write("在「谣言识别」提交文本，在「数据分析」查看语料、模型表现与测试错判。")
        st.markdown("训练流程使用 jieba、TF-IDF 与传统分类器。语料来自 [THUNLP Chinese Rumor Dataset 的 CED 子集](https://github.com/thunlp/Chinese_Rumor_Dataset)。")
        for column, (label, value) in zip(st.columns(len(CREDITS)), CREDITS.items()):
            column.caption(label)
            column.write(value)
    st.caption(NOTICE)


def reset_single(text=None):
    if text is not None:
        st.session_state["single_text"] = text
    st.session_state.pop("single_result", None)


def single_recognition():
    input_area, result_area = st.columns([1.18, 1], gap="medium")
    with input_area, st.container(border=True):
        key = RECOGNITION_MODEL
        text = st.text_area("中文文本", key="single_text", height=185, on_change=reset_single,
                            placeholder="粘贴待识别的文本")
        action, example, clear = st.columns([1.15, 1, .8])
        submitted = action.button("开始识别", type="primary", icon=":material/search:", width="stretch")
        example.button("填入示例", on_click=reset_single, args=(EXAMPLE,), width="stretch")
        clear.button("清空", on_click=reset_single, args=("",), disabled=not text, width="stretch")
        if submitted:
            reset_single()
            try:
                if not clean_text(text):
                    raise ValueError("请输入包含文字或数字的有效文本。")
                model = load_selected(key)
                label = predict_text(model, text)
                decision = float(model.decision_function([text])[0]) if hasattr(model, "decision_function") else None
                features = feature_contributions(model, text)
                timestamp = save_predictions([(text, label)], MODELS[key], "单条")
                st.session_state["single_result"] = (key, text, label, timestamp, decision, features)
            except (OSError, ValueError, DatabaseError) as exc:
                st.error(f"识别未完成：{exc}")
    with result_area, st.container(border=True):
        st.subheader("识别结果")
        result = st.session_state.get("single_result")
        if result is None or result[:2] != (key, text):
            st.caption("提交文本后在这里查看分析结果。")
            return
        _, original, label, timestamp, decision, features = result
        (st.warning if label == "谣言" else st.success)(f"预测类别：{label}")
        st.caption(f"{MODELS[key]} · {timestamp} · {len(original)} 字符")
        with st.expander("查看输入文本"):
            st.text(original)
        if decision is not None:
            st.write(f"决策分数：{decision:+.4f}")
            st.caption("正值倾向谣言，负值倾向非谣言。该分数不是概率。")
        if features:
            with st.expander("查看词项贡献"):
                st.dataframe(pd.DataFrame(features, columns=["词项", "有符号贡献"]),
                             hide_index=True, column_config={"有符号贡献": st.column_config.NumberColumn(format="%.4f")})
                st.caption("贡献为当前文本的 TF-IDF 权重与分类器系数之积，仅解释线性模型的数值输出。")


def reset_batch():
    st.session_state.pop("batch_result", None)


def batch_recognition():
    with st.container(border=True):
        key = RECOGNITION_MODEL
        upload = st.file_uploader("上传 CSV", type="csv", key="batch_upload", on_change=reset_batch)
        st.caption("文件需包含 text 列，支持 UTF-8 或 GB18030。无效文本会保留并标记。")
        action, sample = st.columns(2)
        run = action.button("开始批量识别", type="primary", disabled=upload is None,
                            icon=":material/play_arrow:", width="stretch")
        sample.download_button("下载 CSV 模板", f"text\n{EXAMPLE}\n".encode("utf-8-sig"),
                               file_name="rumor_example.csv", mime="text/csv", on_click="ignore",
                               icon=":material/download:", width="stretch")
        if run and upload is not None:
            reset_batch()
            try:
                with st.spinner("正在识别…"):
                    result = predict_batch(load_selected(key), read_csv(upload.getvalue()))
                    category = result.columns[-1]
                    name = "模型名称"
                    while name in result.columns:
                        name += "_模型"
                    result[name] = MODELS[key]
                    recognized = result[result[category].isin(LABELS.values())]
                    save_predictions(zip(recognized["text"], recognized[category]), MODELS[key], "批量")
                st.session_state["batch_result"] = (key, result, category)
            except (OSError, ValueError, DatabaseError) as exc:
                st.error(f"识别未完成：{exc}")
    stored = st.session_state.get("batch_result")
    if upload is not None and stored is not None and stored[0] == key:
        _, result, category = stored
        with st.container(border=True):
            st.subheader(f"预测结果 · {len(result):,} 条")
            choice = st.selectbox("按预测类别筛选", ["全部", *result[category].unique()], key="batch_filter")
            view = result if choice == "全部" else result[result[category] == choice]
            st.caption(f"当前显示 {len(view):,} 条 · 下载当前筛选结果")
            st.dataframe(view, hide_index=True)
            st.download_button("下载识别结果", export_csv(view), file_name="rumor_predictions.csv",
                               mime="text/csv", on_click="ignore", type="primary", icon=":material/download:")


def recognition(comparison):
    title("谣言识别", "提交文本、批量处理 CSV 或查看历史记录")
    st.caption(NOTICE)
    tab_single, tab_batch, tab_history = st.tabs(["单条识别", "批量识别", "历史记录"])
    available = comparison is not None
    with tab_single:
        st.caption("成功识别的文本会保存到本机历史记录。")
        if not available:
            st.info("缺少模型对比产物，请运行 python -m src.model_comparison。")
        else:
            single_recognition()
    with tab_batch:
        st.caption("成功识别的文本会保存到本机历史记录。")
        if not available:
            st.info("缺少模型对比产物，请运行 python -m src.model_comparison。")
        else:
            batch_recognition()
    with tab_history:
        try:
            history_page()
        except DatabaseError as exc:
            st.error(f"无法查询历史记录：{exc}")


def analysis(comparison):
    title("数据分析", "查看 CED 样本、对照实验与错判案例")
    tabs = st.tabs(
        ["数据集分析", "模型分析", "错误案例分析"],
        key="analysis_tab", on_change="rerun",
    )
    for tab, render in zip(tabs, (dataset_analysis, model_analysis, error_analysis)):
        if tab.open:
            with tab:
                render(comparison)


@st.cache_data
def word_data(path, modified_at, label):
    frame = cached_csv(path, modified_at)
    frequencies = word_frequencies(frame.loc[frame.label == label, "text"])
    return frequencies


@st.cache_data
def cached_word_cloud(path, modified_at, label):
    return word_cloud(word_data(path, modified_at, label))


def dataset_analysis(comparison):
    st.subheader("CED 样本概况")
    data = artifact(CLEAN_PATH)
    data["长度"] = data.text.str.len()
    data["类别"] = data.label.map(LABELS)
    counts = comparison["data_summary"]["clean_counts"]
    raw = sum(comparison["data_summary"]["raw_counts"].values())
    card_metrics([
        ("原始原帖", f"{raw:,}"), ("清洗后样本", f"{len(data):,}"),
        ("平均长度", f"{data['长度'].mean():.1f} 字符"),
        ("最大长度", f"{data['长度'].max():,} 字符"),
    ])
    st.caption(f"非谣言 {counts['0']:,} 条（{counts['0']/len(data):.1%}），谣言 {counts['1']:,} 条（{counts['1']/len(data):.1%}）。")
    for column, name, donut in zip(st.columns(2, gap="medium"), ("类别占比", "类别样本量"), (True, False)):
        with column, st.container(border=True):
            st.subheader(name)
            show_chart(distribution(counts, donut))
    left, right = st.columns(2, gap="medium")
    source = data[["长度", "类别"]]
    with left, st.container(border=True):
        st.subheader("文本长度直方图")
        show_chart(alt.Chart(source).mark_bar(color=COLORS[0]).encode(
            x=alt.X("长度:Q", bin=alt.Bin(maxbins=35), title="正文字符数"),
            y=alt.Y("count():Q", title="样本数"),
        ).properties(height=240))
    with right, st.container(border=True):
        st.subheader("两类文本长度对比")
        show_chart(alt.Chart(source).mark_boxplot(outliers=False, size=45).encode(
            x=alt.X("类别:N", title=None), y=alt.Y("长度:Q", title="正文字符数"),
            color=alt.Color("类别:N", scale=CATEGORY, legend=None),
        ).properties(height=240))
    st.subheader("高频词与词云")
    category = st.segmented_control("词频类别", ["谣言", "非谣言"], default="谣言", required=True)
    word_args = (CLEAN_PATH, CLEAN_PATH.stat().st_mtime_ns, int(category == "谣言"))
    frequencies = word_data(*word_args)
    st.caption("仅对探索性词频过滤常见停用词和单字符词，模型分词规则保持原样。")
    top = pd.DataFrame(frequencies.most_common(20), columns=["词语", "次数"])
    left, right = st.columns([1, 1.12], gap="medium")
    with left, st.container(border=True):
        st.subheader(f"{category} TOP 20")
        show_chart(alt.Chart(top).mark_bar(color=COLORS[0], cornerRadiusEnd=3).encode(
            x=alt.X("次数:Q", title="出现次数"), y=alt.Y("词语:N", sort="-x", title=None),
            tooltip=["词语:N", "次数:Q"],
        ).properties(height=365))
        with st.expander("查看频次表"):
            st.dataframe(top, hide_index=True)
    with right, st.container(border=True):
        st.subheader(f"{category}词云")
        try:
            st.image(cached_word_cloud(*word_args), width="stretch")
        except (OSError, ValueError) as exc:
            st.info(str(exc))
    with st.container(border=True):
        st.subheader("样本预览")
        preview = data.loc[data["类别"] == category, ["post_id", "类别", "长度", "text"]].head(30)
        st.dataframe(preview, hide_index=True, column_config={"post_id": "原帖 ID", "text": "清洗后正文"})
        post_id = st.selectbox("查看选定样本的原始正文", preview.post_id, index=None)
        if post_id is not None:
            path = DATASET / "original-microblog" / f"{post_id}.json"
            if path.is_file():
                record = json.loads(path.read_text(encoding="utf-8-sig"))
                st.text(record.get("text", ""))
            else:
                st.info("原始数据未安装，仍可查看上方的清洗后正文。")


def model_analysis(comparison):
    st.subheader("留出集对照实验")
    models = comparison["models"]
    st.caption(f"训练 {comparison['train_size']:,} 条 · 测试 {comparison['test_size']:,} 条 · 谣言为正类")
    with st.container(border=True):
        st.subheader("六项指标对比")
        show_chart(comparison_chart(models, list(METRIC_LABELS)))
        frame = pd.DataFrame(models)
        st.dataframe(frame[["model", *METRIC_LABELS]].rename(columns={"model": "模型", **METRIC_LABELS}),
                     hide_index=True, column_config={
                         name: st.column_config.NumberColumn(format="%.4f") for name in METRIC_LABELS.values()
                     })
    with st.container(border=True):
        st.subheader("ROC 与 Precision–Recall 曲线")
        left, right = st.columns(2, gap="medium")
        with left:
            st.image(str(RESULTS / "roc_curve.png"), caption="ROC 曲线", width="stretch")
        with right:
            st.image(str(RESULTS / "pr_curve.png"), caption="Precision–Recall 曲线", width="stretch")
        st.caption("PR-AUC 使用梯形积分。LinearSVC 和逻辑回归用决策分数，朴素贝叶斯用正类概率确定曲线排序。")
    matrix_area, efficiency_area = st.columns([.92, 1.25], gap="medium")
    with matrix_area, st.container(border=True):
        st.subheader("混淆矩阵")
        matrix_labels = {
            "naive_bayes": "朴素贝叶斯",
            "logistic_regression": "逻辑回归",
            "linear_svc": "LinearSVC",
        }
        key = st.segmented_control(
            "矩阵模型", list(MODELS), default=comparison["best_model"],
            key="matrix_model", format_func=matrix_labels.get, required=True,
        )
        matrix = next(row["confusion_matrix"] for row in models if row["key"] == key)
        st.dataframe(pd.DataFrame(matrix, index=["真实非谣言", "真实谣言"],
                                  columns=["预测非谣言", "预测谣言"]))
        st.caption("行代表真实标签，列代表模型预测。")
    with efficiency_area, st.container(border=True):
        st.subheader("训练与推理效率")
        table = pd.DataFrame({
            "模型": [row["model"] for row in models],
            "训练（秒）": [round(row["train_seconds"], 3) for row in models],
            "全测试集预测（秒）": [round(row["predict_seconds"], 3) for row in models],
            "模型（KiB）": [round(row["model_bytes"] / 1024, 1) for row in models],
        })
        st.dataframe(table, hide_index=True)
        st.caption("单次进程实测包含文本向量化，模型保存耗时另计。")
    with st.expander("查看三模型混淆矩阵图"):
        st.image(str(RESULTS / "confusion_matrix_comparison.png"), width="stretch")
    st.subheader("实验解读")
    for metric in ("precision", "recall", "f1"):
        best = max(models, key=lambda row: row[metric])
        st.write(f"{METRIC_LABELS[metric]} 最高为 {best['model']}（{best[metric]:.2%}）。")
    st.caption("以上排名来自同一个留出测试集，仅描述本次实验。")


def error_analysis(comparison):
    st.subheader("测试集错判")
    key = model_picker("错判模型", "error_model", comparison["best_model"])
    predictions = artifact(PREDICTIONS_PATH)
    errors = predictions.loc[(predictions.model == key) & (predictions.label != predictions.predicted)].copy()
    misses = int(errors.label.eq(1).sum())
    card_metrics([("错判总数", len(errors)), ("谣言漏判", misses), ("非谣言误报", len(errors) - misses)])
    if errors.empty:
        st.info("该模型在当前测试集没有错判。")
        return
    errors["错误类型"] = errors.label.map({1: "谣言漏判", 0: "非谣言误报"})
    errors["真实标签"] = errors.label.map(LABELS)
    errors["预测标签"] = errors.predicted.map(LABELS)
    type_area, length_area = st.columns(2)
    with type_area:
        kind = st.selectbox("错误类型", ["全部", "谣言漏判", "非谣言误报"])
    with length_area:
        maximum = max(1, int(errors.text_length.max()))
        lower, upper = st.slider("正文长度（字符）", 0, maximum, (0, maximum), key=f"error_length_{key}")
    view = errors[errors.text_length.between(lower, upper)]
    if kind != "全部":
        view = view[view["错误类型"] == kind]
    st.caption(f"符合筛选条件 {len(view):,} 条")
    st.dataframe(view[["post_id", "text", "真实标签", "预测标签", "错误类型", "text_length"]],
                 hide_index=True, column_config={"post_id": "原帖 ID", "text": "清洗后正文", "text_length": "字符数"})
    chosen = st.selectbox("查看错误案例全文", view.post_id.tolist(), index=None)
    if chosen is not None:
        row = view.loc[view.post_id == chosen].iloc[0]
        path = DATASET / "original-microblog" / f"{chosen}.json"
        original = json.loads(path.read_text(encoding="utf-8-sig")).get("text") if path.is_file() else row.text
        st.text(original)
    st.caption("可结合原文观察上下文缺失、转述语气或新闻体裁相似等现象。个案的具体原因需进一步核查。")


def history_page():
    st.subheader("已保存的预测")
    keyword_area, category_area, time_area = st.columns([1.2, .8, 1])
    keyword = keyword_area.text_input("按原文关键词搜索")
    label = category_area.selectbox("历史预测类别", ["全部", *LABELS.values()])
    days = time_area.date_input("按日期范围筛选", value=())
    if len(days) == 1:
        st.info("请选择结束日期。")
        return
    start, end = (days[0].isoformat(), (days[1] + timedelta(days=1)).isoformat()) if days else (None, None)
    rows = history(None if label == "全部" else label, keyword.strip(), start, end)
    st.caption(f"筛选结果 {len(rows):,} 条 · 时间为服务器本地时间")
    if rows.empty:
        st.info("当前筛选没有识别记录。")
        return
    st.dataframe(rows.rename(columns=HISTORY_LABELS), hide_index=True)
    st.download_button("导出历史 CSV", export_csv(rows.rename(columns=HISTORY_LABELS)),
                       file_name="rumor_history.csv", mime="text/csv", on_click="ignore",
                       icon=":material/download:")
    choice = st.selectbox("查看识别详情", rows.id.tolist(), index=None, format_func=lambda item: f"记录 #{item}")
    if choice is not None:
        row = rows.loc[rows.id == choice].iloc[0]
        with st.container(border=True):
            st.write(f"{row.prediction} · {row.model} · {row['mode']} · {row.recognized_at}")
            st.text(row.text)
    st.caption(NOTICE)


with st.sidebar:
    st.html('<div class="brand"><strong>涉网谣言识别</strong><small>CED 文本分类</small></div>')
    page = st.radio("功能导航", PAGES, label_visibility="collapsed")

try:
    comparison = (cached_comparison(COMPARISON_PATH.stat().st_mtime_ns)
                  if page != PAGES[1] or COMPARISON_PATH.is_file() else None)
    handlers = (dashboard, recognition, analysis)
    handlers[PAGES.index(page)](comparison)
except FileNotFoundError:
    st.error("缺少训练产物。请在项目根目录运行 python -m src.model_comparison。")
except DatabaseError as exc:
    st.error(f"无法访问历史数据库：{exc}")
