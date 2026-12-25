# 数据集检查

本地数据来自清华大学 THUNLP 的 [Chinese Rumor Dataset](https://github.com/thunlp/Chinese_Rumor_Dataset)。CED 引用 Song 等人（2018）的 [CED: Credible Early Detection of Social Media Rumors](https://arxiv.org/abs/1811.04175)。本地副本和上游仓库根目录未找到单独的许可证文件。原文及清洗副本用于本地毕业设计实验。

| 文件或目录 | 实际格式与数量 | 项目用途 |
| --- | --- | --- |
| `CED_Dataset/original-microblog/` | 3,387 个 UTF-8 JSON 对象文件，每条原文一个文件 | 读取 `text`，以文件名去扩展名为原帖 ID |
| `CED_Dataset/non-rumor-repost/` | 1,849 个 JSON 数组文件，共 791,563 条转发或评论，其中 309,979 条文本缺失或为空白 | 同名原文标记为 0（非谣言） |
| `CED_Dataset/rumor-repost/` | 1,538 个 JSON 数组文件，共 483,617 条转发或评论，其中 196,628 条文本缺失或为空白 | 同名原文标记为 1（谣言） |
| `rumors_v170613.json` | 31,669 行 JSONL，`rumorText` 无空值，有 27 条空白文本和 3,504 条超出首条的原样重复文本 | 来源档案只含谣言记录，排除出本次二分类实验 |

两个标注目录互斥，所有原帖与标注文件一一匹配。转发和评论可能包含辟谣回复或传播线索，分类输入只采用原文。原文中的 `user`、`time`、`source` 等元数据以及转发中的 `uid`、`mid`、`parent` 等字段均未作为特征。数据未提供独立事件 ID。

原文无空值或清洗后的空文本。清洗前有 58 条超出首条的原样重复文本，规范化后共移除 76 条同标签重复文本，发现 0 条标签冲突样本。去重后为 1,845 条非谣言和 1,466 条谣言，共 3,311 条，可用于二分类。

清洗保留文本中的否定词、时间、地点、数字和上下文。分词时排除纯符号及空白词元，此次实验未使用停用词表。处理结果另存为 UTF-8 CSV。
