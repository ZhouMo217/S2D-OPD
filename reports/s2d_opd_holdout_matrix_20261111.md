# S2D-OPD Held-out 完整矩阵结果（2026-11-11）

> 协议：每个训练 arm 固定使用**验证集（AIME24+25）mean@32 最高**的 checkpoint，只评一次 held-out。
> 数据：`eval/aime26_clean.parquet`（29 题，已剔除训练集泄漏题 AIME26-0）、`eval/hmmt_nov_2025.parquet`（30 题）、`eval/hmmt_feb_2026.parquet`（33 题）。
> 采样：temp 0.7，top_p 0.95，max_tokens 31744，每题 32 次；指标为 mean@32（%）。

## 1. 主结果

| 模型 | 验证集峰值 step | Val24/25 | AIME26 clean（29） | HMMT Nov（30） | HMMT Feb（33） | 三集平均 |
|---|---:|---:|---:|---:|---:|---:|
| base Qwen3-1.7B | — | 41.46 | 34.81 | 26.67 | 29.36 | 30.28 |
| DirectOPD（发布） | — | 50.68 | 42.24 | 32.29 | 31.16 | 35.23 |
| Top-10%（发布） | — | 51.31 | 44.61 | 32.60 | 31.34 | 36.18 |
| Random-10%（发布） | — | 49.27 | 43.43 | 31.15 | 31.25 | 35.28 |
| dense（本次训练） | 220 | 50.94 | 45.26 | 33.02 | 31.44 | 36.57 |
| random10（本次训练） | 100 | 51.25 | 43.43 | 32.60 | 31.53 | 35.85 |
| top10（本次训练） | 200 | 52.76 | 46.44 | **33.44** | **32.20** | **37.36** |
| mass-quota（本次扩展） | 80 | 52.34 | **46.98** | 31.35 | 31.34 | 36.56 |

- 发布模型的 Val24/25 是 AIME24 与 AIME25 两列的均值；训练 arm 的 Val24/25 是训练时验证集峰值（60 题 mean@32）。
- 三集平均 = 三个数据集 mean@32 的简单平均。
- **mass-quota 只在 AIME26 上最高，在 HMMT 两集上低于 top10 / dense；三集平均与 dense 基本持平，低于 top10。**

## 2. 配对 bootstrap（题目级，10000 次）

mass-quota gs80 减去各 arm：

| 对比 | AIME26 clean | HMMT Nov | HMMT Feb | 三集合池（92 题） |
|---|---:|---:|---:|---:|
| vs top10 gs200 | +0.54 [−1.83, +3.02] | −2.08 [−4.90, +0.10] | −0.85 [−3.41, +1.23] | **−0.82 [−2.28, +0.58]** |
| vs dense gs220 | +1.72 [−1.08, +4.63] | −1.67 [−4.90, +1.25] | −0.09 [−1.99, +1.89] | −0.03 [−1.56, +1.53] |
| vs random10 gs100 | **+3.56 [+0.75, +6.90]** | −1.25 [−3.85, +1.15] | −0.19 [−2.08, +1.52] | +0.65 [−0.82, +2.17] |

其他关键对比：

| 对比 | AIME26 clean | HMMT Nov | HMMT Feb | 三集合池 |
|---|---:|---:|---:|---:|
| top10 vs dense | +1.19 [−1.72, +4.31] | +0.42 [−3.02, +3.65] | +0.76 [−1.89, +3.22] | +0.78 [−0.95, +2.45] |

**结论：除“mass-quota 在 AIME26 上优于 random10”外，没有任何对比显著。mass 相对 top10 的三集合池差异为 −0.82 pp，方向甚至略负。**

## 3. 评测噪声

同一个 top10 gs200 checkpoint，在 clean AIME26 上独立评两次：

| 次数 | mean@32 |
|---|---:|
| 第一次（2026-11-11 15:37） | 46.77 |
| 第二次（2026-11-11 18:16） | 46.44 |
| 配对差 | −0.32 pp，SE 1.38，95% CI [−2.26, +3.02] |

mass-quota gs80 两次独立评测均为 46.98。可见单次 29–30 题 ×32 的评测本身有约 0.3–0.5 pp 的波动，**任何小于 1 pp 的差异都不应作为结论**。

## 4. 数据污染处理

- 删除 `AIME26-0`（Patrick/Tanya/Jose 步行题，gt 277）：其题面正文是训练集第 85886 行的**逐字子串**（训练 prompt 只是多加了 “Solve the following math problem…” 前缀和 “Remember to put your answer…” 后缀）。8-gram 覆盖率 0.897。
- 其余 AIME24/25、AIME26 29 题、HMMT Nov/Feb 均无正文子串命中。
- AIME26-0 上：DirectOPD / Top-10% / Random-10% 均 32/32，base 31/32，4 个训练 checkpoint 均 32/32。
- 污染使 AIME26 分数系统性抬高约 1.8–2.1 pp：

| 模型 | 原 30 题 | clean 29 题 | 差 |
|---|---:|---:|---:|
| base | 36.88 | 34.81 | −2.07 |
| DirectOPD | 44.17 | 42.24 | −1.93 |
| Top-10%（发布） | 46.46 | 44.61 | −1.85 |
| Random-10%（发布） | 45.31 | 43.43 | −1.88 |
| top10 gs200 | 48.54 | 46.44 | −2.10 |
| mass gs80 | 48.75 | 46.98 | −1.77 |

dense gs220 / random10 gs100 本次只评了 clean 版本（它们此前从未跑过 AIME26 30 题版本），因此不列入上表。

## 5. 产物路径

- 结果 JSONL：
  - `checkpoints/holdout_dense_gs220/outputs/validation_log/holdout_dense_gs220/0.jsonl`
  - `checkpoints/holdout_random10_gs100/outputs/validation_log/holdout_random10_gs100/0.jsonl`
  - `checkpoints/holdout_top10_gs200/outputs/validation_log/holdout_top10_gs200/0.jsonl`
  - `checkpoints/holdout_mass_gs80/outputs/validation_log/holdout_mass_gs80/0.jsonl`
- 队列日志：`logs/holdout_matrix_queue.log`（4 个 run 均 rc=0，16:24–20:04）
- 汇总脚本：`repro/summarize_holdout.py`、`repro/paired_bootstrap.py`
- 去污染记录：`eval/CONTAMINATION.md`，数据 `eval/aime26_clean.parquet`
