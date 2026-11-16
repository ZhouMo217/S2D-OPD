# 多种子 + 预算对齐实验方案（2026-11-11）

## 目标

回答两个问题：

1. **预算对齐**：mass-quota 实际 keep ratio 约 11.4%，而 top-10% 是 10%。在相同平均 token 预算下，mass-quota 是否仍优于固定 top-k？
2. **多种子**：mass-quota 与 top-10% 的差异是否大于训练/采样随机性？

## 方案

### A. 预算对齐（新增 1 个 run）

| 项目 | 设置 |
|---|---|
| arm | Top-11.3%（ladder `88.7_100`） |
| loss 归一化 | `JS_BUDGET_NORMALIZE=True`，`JS_TOP_FRACTION=0.10`（与 mass-quota 的归一化参考完全一致） |
| 对照 | mass-quota seed0（实际 keep ratio 11.39%，p50 11.39%） |
| rollout seed | 0 |
| 步数 | 300 |

这样两臂的选中 token 数（约 11.3%）和每 token 的 loss 权重（都按 10% 参考预算归一化）都对齐，唯一差异是“按 JS 排名取 top 11.3%”还是“按 mass 覆盖 50% 自适应选”。

### B. 多种子（新增 4 个 run）

| arm | seed1 | seed2 | 已有 seed0 |
|---|---|---|---|
| top-10% | `step2_top10_seed1` | `step2_top10_seed2` | `step2_top10`（复用） |
| mass-quota ρ=0.5 | `js_mass_quota_seed1` | `js_mass_quota_seed2` | `js_mass_quota_gs*`（复用） |

- seed 通过 `ROLLOUT_SEED` 传给 `actor_rollout_ref.rollout.seed`，控制 vLLM 采样 RNG。
- 数据顺序保持 `data.shuffle=False`（与原实验一致）；seed 只改变每个 step 采到的轨迹，不改变 prompt 顺序。
- top-10% 两臂保持 `JS_BUDGET_NORMALIZE=False`（与原 top10 一致）；mass 两臂保持 `True`（与原 mass 一致）。

### C. 评测协议

- **主口径：固定 step 300**（每个 run 训练预算完全相同，不做 checkpoint cherry-picking）。
- **副口径：验证集最优 checkpoint**（与之前矩阵一致），用于对照。
- 每个 checkpoint 在 clean AIME26（29 题）+ HMMT Nov（30）+ HMMT Feb（33）上评 mean@32，每题 32 次。
- 报告每个 arm 的 3-seed mean ± std（主口径 step 300）；对同 seed 的 mass vs top10 做题目级配对 bootstrap，再汇总。

### D. 资源与时间

- 8×H200 顺序跑 5 个 run；参考历史：top10/mass 300 步各约 12.6 h → 合计约 **63 h（2.6 天）**。
- 评测：7 个 step300 checkpoint（新 5 个 + 已有 top10/mass seed0）+ 5 个新 run 的验证最优 checkpoint，每个约 1 h → 合计约 12 h。
- 训练期间停 gpu_keep；训练队列结束后自动重启占卡，评测队列开始前再停。
- 产物：`checkpoints/<run>/global_step_*`、`logs/<run>.log`；评测结果 `checkpoints/holdout_<run>_hs<step>/`。

## 实现改动

- worktree `scripts/train_s2d_opd.sh` 新增 `ROLLOUT_SEED`，并传 `+actor_rollout_ref.rollout.seed`。
- 新增 `.claude/run_seed_budget_queue.sh` 顺序训练队列。
- 先用 1 step smoke test 验证 seed 参数和启动路径，再启动长队列。
