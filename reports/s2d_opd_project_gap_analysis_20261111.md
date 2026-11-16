# S2D-OPD 项目完整性差距分析（2026-11-11）

> 基于当前仓库、日志、checkpoint、报告和 2026-11-11 补跑的 held-out 结果。
> 结论：**复现主线已经跑通，但距离“可作为完整研究项目交付”还差 5 类东西：干净的 held-out、完整实验矩阵、统计显著性、可复现工程、结果交付物。**

---

## 0. 已经完成的部分

| 模块 | 状态 |
|---|---|
| Step-1 论文复现 | 4 个发布模型 × 5 个数据集，全部在论文 ±3 pp 内（`repro/run_eval_step1.sh`、`repro/summarize.py`） |
| Step-2 同预算训练 | dense / top10 / random10 各 300 steps，15 个 checkpoint（`repro/run_train_step2.sh`） |
| Mass-quota 扩展 | 300 steps，15 个 checkpoint，独立 worktree 分支 `ada4fe4` |
| AIME26 held-out | top10 gs200/gs300、mass-quota gs80/gs300 已评（本次新增） |
| Held-out 全矩阵 | **已补齐（2026-11-11 晚）**：dense/random10/top10/mass 四个验证集最优 checkpoint × clean AIME26 + HMMT Nov/Feb，结果见 `reports/s2d_opd_holdout_matrix_20261111.md` |
| 实验报告 | `reports/s2d_opd_mass_quota_experiment_report_20261106.html`（仅 mass-quota） |

Step-1 复现结果（mean@32，%）：

| 模型 | AIME24 | AIME25 | AIME26 | HMMT Nov | HMMT Feb |
|---|---:|---:|---:|---:|---:|
| base Qwen3-1.7B | 48.2 | 34.7 | 36.9 | 26.7 | 29.4 |
| DirectOPD | 57.8 | 43.5 | 44.2 | 32.3 | 31.2 |
| Top-10%（发布） | 59.4 | 43.2 | 46.5 | 32.6 | 31.3 |
| Random-10%（发布） | 57.3 | 41.2 | 45.3 | 31.1 | 31.2 |

Step-2 / 扩展的训练验证峰值：

| run | 验证集峰值 step | Val24/25 |
|---|---:|---:|
| dense | 220 | 50.94 |
| random10 | 100 | 51.25 |
| top10 | 200 | 52.76 |
| mass-quota | 80 | 52.34 |

---

## 1. P0：科学证据缺口（不补就不能下结论）

### 1.1 AIME26 已被训练数据污染

- `eval/aime26.parquet` 的 **AIME26-0**（Patrick/Tanya/Jose 步行题，ground truth 277）与训练集
  `datasets/train/skywork-or1-math-dapo-original.parquet` 中的题目 **正文逐字相同**（只差指令后缀）。
- 8-gram 覆盖率 90.4%；其余 AIME24/25、HMMT 所有题目的 exact-body 匹配均为 0。
- 该题在本次 4 个训练 checkpoint 上 **32/32 全对**；发布模型 DirectOPD/Top-10/Random-10 也是 100%，base 也有 96.9%。
- 影响：AIME26 的绝对分数被 **系统性抬高约 1.8 pp**（去掉该题后）：

| run | 含污染题 | 去掉 AIME26-0 |
|---|---:|---:|
| mass-quota gs80 | 48.75 | 46.98 |
| mass-quota gs300 | 46.56 | 44.72 |
| top10 gs200 | 48.54 | 46.77 |
| top10 gs300 | 47.08 | 45.26 |

**已处理（2026-11-11）：** 新建 `eval/aime26_clean.parquet`（29 题，剔除 AIME26-0），并重算了所有已有结果；检查记录见 `eval/CONTAMINATION.md`。下文两套数字保留作对照。

**要补：** 无（已完成）；后续所有 AIME26 报告应统一使用 clean 版本。

### 1.2 Held-out 矩阵不完整

**已补齐（2026-11-11 晚）**，4 个主 arms × 3 个 held-out 集全部跑完（详见 `reports/s2d_opd_holdout_matrix_20261111.md`）：

| 模型 | AIME26 clean | HMMT Nov | HMMT Feb | 三集平均 |
|---|---:|---:|---:|---:|
| dense gs220 | 45.26 | 33.02 | 31.44 | 36.57 |
| random10 gs100 | 43.43 | 32.60 | 31.53 | 35.85 |
| top10 gs200 | 46.44 | 33.44 | 32.20 | **37.36** |
| mass-quota gs80 | **46.98** | 31.35 | 31.34 | 36.56 |

结论：mass-quota 只在 AIME26 上领先，在 HMMT 两集上低于 top10/dense；三集平均与 dense 持平、低于 top10。**原“矩阵不完整”缺口已关闭。**

### 1.3 统计显著性没有报告

- 全部实验 **1 个 seed**（训练 seed；评测采样 seed 之外没有独立重复训练）。
- 旧 AIME26（clean 29 题）配对检验：mass gs80 − top10 gs200 = **+0.21 pp**，配对标准误 1.37 pp，**95% CI [−2.48, +2.90]**。
- 2026-11-11 全矩阵重跑后的题目级配对 bootstrap：
  - mass gs80 − top10 gs200：AIME26 **+0.54 [−1.83, +3.02]**，HMMT Nov **−2.08 [−4.90, +0.10]**，HMMT Feb **−0.85 [−3.41, +1.23]**，三集合池 **−0.82 [−2.28, +0.58]**；
  - mass gs80 − dense gs220：三集合池 **−0.03 [−1.56, +1.53]**；
  - mass gs80 − random10 gs100：三集合池 **+0.65 [−0.82, +2.17]**（仅 AIME26 单集 +3.56 [+0.75, +6.90] 显著）。
- 同一 top10 gs200 checkpoint 独立评两次 AIME26：46.77 vs 46.44（差 −0.32 pp），说明单次评测噪声约 0.3–0.5 pp。
- 30 题 × 32 采样的配对 CI 宽度约 ±2.5–3 pp；**当前任何 <1 pp 的结论都不显著**。

**要补：** 至少 3 个训练 seed；报告 mean ± std；按数据集分层报告 paired bootstrap；明确写“mass-quota 相对 top10 在 held-out 上没有稳定优势”。

### 1.4 预算没有对齐

- mass-quota 实际 keep ratio 均值 **11.31%**（p50 轨迹 10.47%–12.11%），不是严格的 10%。
- 因此“mass vs top10”不是等 token 预算对照。

**要补：** 固定 Top-11.3% vs Mass-50%，或调 ρ 使 mass 均值≈10%，并报告实际 token 数 / wall-clock。

### 1.5 checkpoint 选择协议仍未固定

- 报告同时给 step 300 和验证峰值；不同 arm 的峰值 step 不同（mass 80、top10 200、random10 100、dense 220）。
- 用 15 个 checkpoint 反复看验证集，存在选择偏差。

**要补：** 固定协议（例如“验证集 mean@32 最高的 checkpoint”一次性选定，再报 held-out），并在所有 arm 上一致执行。

---

## 2. P1：实验覆盖缺口

仓库已经有入口但**没有任何结果日志**的实验：

| 实验 | 入口 | 结果 |
|---|---|---|
| Bottom-10%（负对照） | `scripts/train_justrl_qwen_js_bottom10.sh` | 无 |
| Ladder / 百分位区间 | `scripts/train_ladder.sh` | 无 |
| 绝对阈值选择 | `JS_TOKEN_SELECTION_MODE=absolute` | 无 |
| 散度估计器 RKL / FKL | `DIVERGENCE_ESTIMATOR` | 无 |
| 聚合方式 batch-agg vs response-agg | 参数已支持 | 无 |
| Mass quota ρ 扫描 | mass-quota 分支 | 只有 ρ=0.5 |
| Budget normalization on/off | `JS_BUDGET_NORMALIZE` | 无消融 |

**要补：** 先确认论文主张必需哪些；至少补 bottom-10（负对照）、ρ 扫描、normalization 消融。其余可作为附录。

---

## 3. P0：工程 / 可复现缺口

### 3.1 关键代码没有提交

主仓库：

```
 M scripts/eval.sh                # eval-only 必需：MINI_BATCH_SIZE=16 + REWARD_MODE=opd_kl
 M scripts/train_s2d_opd.sh       # REWARD_MODE 可配置
 M verl/verl/experimental/dataset/sampler.py
```

mass-quota worktree：

```
 M verl/verl/experimental/dataset/sampler.py
 M verl/verl/workers/actor/dp_actor.py   # 4 行 metric-shape 修复
```

报告自己也写了“为了真正可复现，应先将这 19 行变更提交”。目前 fresh clone 的 `scripts/eval.sh` 很可能直接失败。

### 3.2 复现资产不在 git 里

`git status` 显示：

```
?? .claude/        # 308 GB，含 worktree + checkpoints
?? repro/          # step1/step2 复现脚本、setup_env.sh、summarize.py
?? reports/        # 唯一一份实验报告
```

`git clean -fdx` 或重新 clone 会丢掉全部复现脚本和报告；`.claude/` 又大到不能直接 add。

### 3.3 环境不可复现

- `repro/setup_env.sh` 未跟踪，且没有 lockfile；`vllm==0.11.0` 之外的依赖是范围约束。
- 虚拟环境没装 `pytest`，`verl/tests/` 和 mass-quota 单测都跑不了。
- `scripts/train_s2d_opd.sh` 默认 `PYTHON_BIN=/usr/bin/python3.12`，本机不存在；文档只说“可覆盖”。
- `repro/` 里硬编码 `/mnt/data-1/models/Qwen3-1.7B` 和 `/mnt/workspace/...`，换机器需手改。
- 没有硬件要求、单次训练/评测耗时、显存占用说明。

### 3.4 没有 CI / lint / 项目级测试

- 无 `.github/`、无 CI、无 pre-commit、无 root `pyproject.toml`/`Makefile`。
- 主分支没有 token-selection 的单测；mass-quota 的 `test_js_mass_quota.py` 只在 worktree。
- `pytest` 都没装，等于测试从未在标准流程里跑过。

### 3.5 没有统一的“一键复现”

- `repro/` 脚本没有写进 README/docs；`summarize.py` 也只认 `step1_eval_*` 日志。
- 没有 Makefile / 总控脚本把“环境 → step1 → step2 → held-out → 汇总”串起来。
- 没有把“论文表格行 → 脚本 → 日志 → 数字”的映射固定下来。

### 3.6 产物管理

- checkpoints 964 GB + `.claude` 308 GB；没有保留/清理策略。
- HF 合并权重目前只在 `checkpoints/*_hf`，没有模型卡、没有上传脚本、没有校验和。
- 没有把 mass-quota 分支合并回 main 或建立正式分支/remote；目前只在本地 worktree。

---

## 4. 交付 / 写作缺口

- README 仍是上游原始 README：**没有本次复现结果表**，没有指向 `reports/`，没有说明 mass-quota 扩展。
- 唯一报告只覆盖 mass-quota，不覆盖 step1/step2 全貌；没有图（验证曲线、token 预算分布、JSD 分布）。
- 没有实验矩阵文档（论文 Table X ↔ 本次复现 ↔ 数字 ↔ 日志路径）。
- `eval/` 数据集没有来源、许可、题目数、checksum、污染检查记录。
- 没有 CHANGELOG / 贡献指南；CITATION 只在 README 的 bibtex 里。

---

## 5. 建议的“完成定义”

### P0（建议先做，1–2 天）

1. **去污染**：删除或替换 AIME26-0；重算所有 AIME26 数字（含/不含两套）。
2. **补 held-out 矩阵**：dense gs220、random10 gs100 的 AIME26 + HMMT Nov/Feb；top10 gs200、mass gs80 的 HMMT Nov/Feb。
3. **提交代码**：主仓库 3 个修改 + worktree 2 个修改；`repro/`、`reports/` 纳入 git；`.claude/` 加进 `.gitignore`。
4. **写结果表 + 统计**：统一 checkpoint 协议，报告配对 bootstrap 95% CI。
5. **修环境**：`setup_env.sh` 加 pytest + lockfile；文档写清硬件、耗时、路径覆盖。

### P1（1 周）

6. 预算对齐：Top-11.3% vs Mass-50%（或调 ρ）。
7. 关键 arms 跑 3 seeds。
8. Mass-quota 消融：ρ ∈ {0.4,0.5,0.6}、normalization on/off。
9. 补 bottom-10 负对照。

### P2（可选）

10. Ladder / absolute / RKL / FKL / aggregation 消融。
11. 发布 HF checkpoint + 模型卡 + 校验和。
12. CI（CPU 单测 + lint）。

---

## 6. 证据索引

- 污染检查：本文档基于 `eval/aime26.parquet` 与 `datasets/train/skywork-or1-math-dapo-original.parquet` 的 exact-body / 8-gram 比对。
- AIME26 生成：`checkpoints/{js_mass_quota_gs80,js_mass_quota_gs300,step2_top10_gs200,step2_top10_gs300}_aime26/outputs/validation_log/.../0.jsonl`
- 训练日志：`logs/step2_{dense,top10,random10}.log`、`.claude/worktrees/js-mass-quota/logs/...mass_quota....log`
- 现有报告：`reports/s2d_opd_mass_quota_experiment_report_20261106.html`
- 复现脚本：`repro/run_eval_step1.sh`、`repro/run_train_step2.sh`、`repro/summarize.py`、`repro/setup_env.sh`
