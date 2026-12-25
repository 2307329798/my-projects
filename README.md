# 涉网谣言识别系统

用传统机器学习对中文网络文本进行二分类。界面采用三个一级入口。系统首页提供总览，谣言识别与数据分析下各有三个功能标签。

本系统基于文本内容进行机器学习分类，预测结果仅供参考，不代表事实核查结论。

## 快速开始

在项目根目录操作。推荐 Python **3.10**，本项目使用 Python **3.10.22** 和 [requirements.txt](requirements.txt) 中锁定的依赖版本完成验证。主要依赖包括 Streamlit、scikit-learn、jieba、pandas、NumPy、joblib、Matplotlib、Altair 和 wordcloud。训练和加载模型时请使用同一组依赖版本。

Linux 或 macOS：

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Windows PowerShell：

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

如果已有 Python 3.10 虚拟环境，也可使用该环境的解释器执行安装和启动命令。打开终端显示的地址，默认是 [http://localhost:8501](http://localhost:8501)。项目级 Streamlit 配置已关闭使用统计。

首次运行需要三份分类器模型、清洗数据及实验产物。如果发布包包含这些产物，可直接启动。若缺少产物，按下方步骤准备数据并训练。

## 准备数据与训练

训练使用 THUNLP 发布的 [Chinese Rumor Dataset](https://github.com/thunlp/Chinese_Rumor_Dataset) 中的 CED 子集。将下载的原始目录整理为以下结构，保留原始文件名：

```text
dataset/
└── Chinese_Rumor_Dataset-master/
    └── CED_Dataset/
        ├── original-microblog/
        ├── non-rumor-repost/
        └── rumor-repost/
```

原文文件与两个标注目录通过同名文件匹配。标签 0 为非谣言，标签 1 为谣言。数据字段、质量检查及来源见 [数据集分析](DATASET_ANALYSIS.md)。

Linux 或 macOS：

```bash
.venv/bin/python -m src.model_comparison
```

Windows PowerShell：

```powershell
.\.venv\Scripts\python.exe -m src.model_comparison
```

训练流程为文本清洗、去重、按相似文本分组进行约 80:20 的分层划分，然后通过 jieba 分词、TF-IDF 和三个候选分类器分别拟合 Pipeline。训练完成后会生成三个 joblib 文件、清洗样本表、测试集逐样本预测、指标 JSON／CSV 及 ROC、PR、混淆矩阵图。原 `python -m src.train` 仍可用于单独重跑旧版 LinearSVC 基线。

## 使用界面

| 一级入口 | 二级标签或内容 |
| --- | --- |
| 系统首页 | 样本数量及类别分布、模型性能概览、最近识别活动、折叠的系统与开发者说明 |
| 谣言识别 | **单条识别**、**批量识别**、**历史记录** |
| 数据分析 | **数据集分析**、**模型分析**、**错误案例分析** |

- **单条识别**可选择三个分类器，查看类别、模型名称、时间、长度以及线性模型的词项贡献。
- **批量识别**读取含 `text` 列的 CSV，确认后开始，按类别筛选并导出当前结果。
- **历史记录**支持类别、日期、关键词筛选、详情和导出。
- **数据集分析**展示数量、长度、两类 TOP 20 与词云。无法识别系统中文字体时，可安装 Noto Sans CJK 或将 `RUMOR_CJK_FONT` 指向中文 TTF/TTC 文件。
- **模型分析**对比六项指标、ROC／PR 曲线、混淆矩阵与训练及推理效率。
- **错误案例分析**按模型、错误方向和正文长度筛选实际测试样本。

成功识别的文本及预测结果保存在 `data/history.sqlite3`，供本机界面查询。可通过 `RUMOR_HISTORY_DB` 指定其他数据库文件。系统没有用户身份隔离，多人共用时会共享同一份历史记录。

CSV 示例：

```csv
id,text
001,今天下午图书馆发布了寒假开放时间。
002,网传某地发生重大事件，请注意辨别消息来源。
003,
```

首页底部「系统说明与开发者信息」中的署名可在 `app.py` 的 `CREDITS` 中填写。

## 实验结果

训练集 2,656 条，测试集 655 条。Precision、Recall 和 F1-score 以谣言为正类。

| 模型 | Accuracy | Precision | Recall | F1-score | ROC-AUC | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MultinomialNB | 0.7649 | 0.9650 | 0.4808 | 0.6419 | 0.9031 | 0.8940 |
| LogisticRegression | 0.8244 | 0.8675 | 0.7073 | 0.7793 | 0.8974 | 0.8872 |
| LinearSVC | 0.8412 | 0.8617 | 0.7596 | 0.8074 | 0.9066 | 0.9035 |

详细设置和效率结果见 [模型对比实验](MODEL_COMPARISON_REPORT.md)，功能验收见 [系统测试报告](SYSTEM_TEST_REPORT.md)。

## 项目结构

```text
.streamlit/config.toml   Streamlit 项目配置
app.py                   网页入口
ui.css                   页面样式
requirements.txt         Python 依赖版本
src/                     数据加载、预处理、训练和预测
dataset/                 训练所需原始数据
data/processed/          训练生成的清洗结果
models/                  训练生成的模型
results/                 训练生成的指标和图表
```

论文材料见 [毕业设计论文初稿](毕业设计论文初稿.md) 和 [参考文献核查](参考文献核查.md)。
