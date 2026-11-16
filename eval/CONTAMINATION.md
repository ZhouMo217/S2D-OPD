# AIME26 去污染记录（2026-11-11）

`eval/aime26_clean.parquet` 是从 `eval/aime26.parquet`（30 题）删除 1 道污染题后的 29 题版本。

## 被删除的题

- index: `AIME26-0`
- 内容: Patrick / Tanya / Jose 步行题（ground truth 277）
- 原因: 题目正文是训练集 `datasets/train/skywork-or1-math-dapo-original.parquet` 第 85886 行 prompt 的**逐字子串**（训练 prompt 只是额外包了 “Solve the following math problem step by step…” 前缀和 “Remember to put your answer…” 后缀）。归一化后 8-gram 覆盖率 0.897。
- 实测: 4 个训练 checkpoint 在该题上均 32/32 全对；发布的 DirectOPD / Top-10% / Random-10% 也是 100%，base Qwen3-1.7B 为 96.9%。

## 检查方法

对 `eval/aime26.parquet` 每一题的 user 正文做 NFKC + 小写 + 非字母数字转空格归一化，与 105,055 条训练 prompt 比较：
1. 归一化 exact match；
2. 子串包含；
3. 8-gram 覆盖率（取训练集中最大值）。

结果：只有 `AIME26-0` 命中（8-gram 0.897），其余 29 题最大 8-gram 覆盖率均低于 0.5。
AIME24 / AIME25 / HMMT Nov 2025 / HMMT Feb 2026 的 exact-body 匹配均为 0。

## 使用方式

- 所有新评测使用 `eval/aime26_clean.parquet`。
- 已有评测结果（`checkpoints/*/outputs/validation_log/*/0.jsonl`）可按题目重建，剔除 `AIME26-0` 后重算，无需重新生成。
- 报告口径：AIME26 只报 29 题 clean 版本；如需对照，原始 30 题版本在附录注明含 1 道训练集泄漏题。
