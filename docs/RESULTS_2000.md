# 2000 步上限下的权重选优与参考仓公平对比

- 日期：2026-12-17
- 统一评测协议：
  - Webots R2025a，原始 `worlds/empty.wbt`（7 面墙，wall4 原始 30° 斜墙 `NAV_WALL4_MODE=normal`）
  - `NAV_MAX_STEPS=2000`（32 ms/步 ≈ 64 s）
  - 30 局，`NAV_SEED=0`，四组运行的 30 局墙位和出生点完全相同（已逐局校验）
  - 成功判定：5 台全部在目标 0.18 m 内并保持 3 步；碰撞判定：几何碰撞（墙/场地边界/机器人间距）；确定性策略
- 最优权重：**`models/p4/final.pt`**（P4 从 P1.3 best 续训 200k 的 final），配合默认 P7 规则层和 `NAV_GEODESIC=0`
- **最终解法（2026-12-17 确认）**：`models/p4/final.pt` + P7 规则层 + 2000 步上限 + wall4 normal + `NAV_GEODESIC=0`。多种子 80 局 success **93.8%**（95% CI 86.2–97.3%）、arrived 96.8%、collisions 10.65/局、steps 1036.8；同协议参考仓 actor 55.0% / 87.5% / 46.02 / 1270.2（见第 4 节）。
- 参考仓策略：`nav_task-main/juji-chanjing - dongtai/controllers/supervisor_manager/models/saved/sac_mid/actor_sac`
  - 使用参考仓 11 维观测约定（`NAV_MODE=eval_ref`、`NAV_REFERENCE_OBS=1`）
  - 关闭我们所有手写规则层（`run_reference_eval` 强制关闭 recovery/final approach/parking）
  - 同一环境、同一 2000 步上限、同一成功/碰撞判定

## 1. 候选权重（2000 步，30 局，同一批墙位/出生点）

| 方法 | success（5 台全到） | arrived | collisions/局 | steps | 代理 score（@2000） |
|---|---|---|---|---|---|
| **P4 final + P7 规则** | **96.7%（29/30）** | **99.3%** | **9.83** | **1033.0** | **0.494** |
| P5 best + P7 规则 | 86.7%（26/30） | 92.0% | 10.17 | 1076.5 | 0.460 |
| P1.3 best + P7 规则 | 83.3%（25/30） | 96.7% | 12.73 | 1135.2 | 0.473 |
| 参考仓 actor（无规则） | 63.3%（19/30） | 90.7% | 46.93 | 1163.5 | 0.446 |
| P4 final 纯策略（关闭规则） | 13.3%（4/30） | 42.7% | 44.43 | 1845.3 | 0.186 |

（代理 score = 0.4×arrived + 0.4×arrived×max(0, 1-collisions/5) + 0.2×max(0, 1-steps/2000)，仅作参考；因为 collisions>5 时碰撞项归零，排名主要反映 arrived 与 steps。）

### P4 final + P7 的细节

- 唯一失败局：ep9，4 台到达，car1 最终距目标 0.222 m（始终未进 0.18 m，stuck 1141 步），整局碰撞 26 次。
- 成功局平均碰撞 9.3；成功步数 min 434、max 1873、mean 约 1020，其中 9 局超过 1000 步（ep1 1353、ep7 1198、ep10 1382、ep16 1282、ep19 1171、ep20 1460、ep21 1655、ep26 1873、ep2 1334 等）。
- 与参考仓对照：参考仓成功的 19 局 P4 全部成功；参考仓失败的 11 局（ep1/2/6/8/10/11/16/17/19/21/26）P4 成功 10 局（仅 ep9 相反）。

## 2. 公平性说明（重要）

1. **同一环境/同一局**：全部使用同一份 world、同一 30 局 seed-0 墙位与出生点、同一 2000 步上限、同一到达/碰撞判定；参考仓 actor 用自己的参考观测约定（11 维），我们的模型用我们设计的 22 维观测，这是两种方法本身的差异。
2. **完整系统 vs 参考仓**：P4 final + P7 规则层（96.7%/99.3%/9.83/1033）对参考仓 actor 无规则（63.3%/90.7%/46.93/1163.5）。
   我们的完整系统包含手写执行层（信息素引导脱困、最后接近、车位）；参考仓仓库没有这些层，所以参考仓按原样关闭规则层。
3. **纯策略 vs 参考仓（都关闭手写规则）**：P4 final 单独网络只有 **13.3% success / 42.7% arrived / 44.43 collisions**，明显低于参考仓的 63.3%/90.7%/46.93。
   原因：P4/P1 训练时规则层一直开启（回放池里存的是规则覆盖后的动作），网络本身从未被要求完整独立完成导航；关掉规则后大量车在原地/墙边打转。
   **结论必须分开说**：如果评分允许手写执行层，P4 final + P7 是明显最好的方案；如果要求纯 RL 无任何手写规则，当前权重并不如参考仓，需要重新在关闭规则层的条件下训练纯策略（或者在评分允许范围内保留规则层）。

## 3. 复现命令

```bash
cd nav_rl_project
WEBOTS="/c/Program Files/Webots/msys64/mingw64/bin/webots.exe"

# 最优权重 P4 final（2000 步，30 局，P7 规则开启，NAV_GEODESIC=0）
NAV_MODE=diagnose NAV_MODEL_PATH=models/p4/final.pt NAV_EVAL_EPISODES=30 \
  NAV_GEODESIC=0 NAV_WALL4_MODE=normal NAV_MAX_STEPS=2000 \
  NAV_DIAG_PATH=logs/diag_p4_final_2000_30.jsonl \
  "$WEBOTS" --batch --mode=fast --no-rendering --stdout --stderr worlds/empty.wbt

# 参考仓 actor（2000 步，30 局，规则关闭）
NAV_MODE=eval_ref NAV_REFERENCE_OBS=1 NAV_REF_EPISODES=30 NAV_MAX_STEPS=2000 \
  NAV_LOG_DIR=logs/ref_2000_eval \
  "$WEBOTS" --batch --mode=fast --no-rendering --stdout --stderr worlds/empty.wbt

# P4 final 纯策略（2000 步，30 局，关闭所有规则层）
NAV_MODE=diagnose NAV_MODEL_PATH=models/p4/final.pt NAV_EVAL_EPISODES=30 \
  NAV_GEODESIC=0 NAV_WALL4_MODE=normal NAV_MAX_STEPS=2000 \
  NAV_RECOVERY=0 NAV_FINAL_APPROACH=0 NAV_PARK_SLOTS=0 NAV_PARK_ON_ARRIVAL=0 \
  NAV_DIAG_PATH=logs/diag_p4_pure_2000_30.jsonl \
  "$WEBOTS" --batch --mode=fast --no-rendering --stdout --stderr worlds/empty.wbt
```

数据：
- `logs/diag_p4_final_2000_30.jsonl`、`logs/diag_p5_p7_2000_30.jsonl`、`logs/diag_p1_p7_2000_30.jsonl`
- `logs/ref_2000_eval/eval_reference.csv`
- `logs/diag_p4_pure_2000_30.jsonl`
- `logs/compare_2000_candidates.txt`、`logs/compare_2000_pure.txt`

注：`config.py` 的 `MAX_STEPS` 默认已改为 **2000**（最终解法）；`NAV_MAX_STEPS=1000` 可复现与参考仓一致的旧设置。`run_gui.bat` 也已切到 `models/p4/final.pt` + `NAV_MAX_STEPS=2000` + `NAV_GEODESIC=0`。

## 4. 多种子复核（最终解法确认）

seed 0 沿用已有 30 局，seed 1–5 各 10 局，共 **80 局/方法**；每个 seed 内 P4 与参考仓使用同一随机流（同墙位/出生点）。数据在 `logs/multiseed/`，汇总脚本 `tools/summarize_multiseed.py`，输出 `logs/multiseed_summary.txt`。

| seed | 方法 | n | success（Wilson 95% CI） | arrived | collisions/局 | steps |
|---|---|---|---|---|---|---|
| 0 | P4+P7 | 30 | 96.7%（83.3–99.4%） | 99.3% | 9.83 | 1033.0 |
| 0 | ref | 30 | 63.3%（45.5–78.1%） | 90.7% | 46.93 | 1163.5 |
| 1 | P4+P7 | 10 | 100.0%（72.2–100%） | 100.0% | 8.30 | 974.5 |
| 1 | ref | 10 | 40.0%（16.8–68.7%） | 88.0% | 28.80 | 1404.5 |
| 2 | P4+P7 | 10 | 90.0%（59.6–98.2%） | 90.0% | 9.80 | 1080.4 |
| 2 | ref | 10 | 50.0%（23.7–76.3%） | 88.0% | 62.50 | 1454.7 |
| 3 | P4+P7 | 10 | 80.0%（49.0–94.3%） | 88.0% | 13.70 | 1215.2 |
| 3 | ref | 10 | 60.0%（31.3–83.2%） | 84.0% | 65.30 | 1254.3 |
| 4 | P4+P7 | 10 | 100.0%（72.2–100%） | 100.0% | 9.00 | 850.0 |
| 4 | ref | 10 | 40.0%（16.8–68.7%） | 84.0% | 26.80 | 1429.0 |
| 5 | P4+P7 | 10 | 90.0%（59.6–98.2%） | 98.0% | 14.90 | 1075.4 |
| 5 | ref | 10 | 60.0%（31.3–83.2%） | 84.0% | 44.00 | 1129.0 |
| **合并** | **P4+P7** | **80** | **93.8%（86.2–97.3%）** | **96.8%** | **10.65（±2.24）** | **1036.8** |
| **合并** | **ref** | **80** | **55.0%（44.1–65.4%）** | **87.5%** | **46.02（±14.00）** | **1270.2** |

- 配对 80 局：success 不一致对中 P4-only **33** 局、ref-only **2** 局；collisions 67/80 局 P4 更低（1 局相同、12 局更高），平均每局少 35.38 次。
- P4+P7 的 5 个失败局（共 80 局）：seed0 ep9（4/5 到达，一台 0.22 m）、seed2 ep9（0/5 到达，`recovery_events=0`，no-trail 死角）、seed3 ep4（0/5，`recovery_events=0`）、seed3 ep10（4/5，一台 0.37 m）、seed5 ep7（4/5，一台 0.86 m、碰撞 71）。
- 结论：**P4 final + P7 规则在 2000 步上限下的多种子 success 93.8%，确认属于 90%+ 级别**，选定为最终解法；剩余失败仍是少量 no-trail 死角和 4/5 近终点掉队，没有系统性环境不可达。
