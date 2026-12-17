# 时间上限（MAX_STEPS）消融：1000 → 2000 步（P5 best + P7 规则）

- 日期：2026-12-17
- 模型/规则 baseline：`models/p5/best.pt`、`NAV_GEODESIC=1`、P7 规则层、`NAV_WALL4_MODE=normal`（原始斜墙）
- 改动：`config.py` 的 `MAX_STEPS` 支持 `NAV_MAX_STEPS` 覆盖（**当前默认 2000，最终解法**；`NAV_MAX_STEPS=1000` 可复现与参考仓一致的旧设置）
- 测试方式：`NAV_MODE=diagnose`，每个设置 30 局；同一批次内墙位和出生点完全相同（脚本批次 30/30 一致；无脚本 seed-0 批次 30/30 一致）
- 原始数据：
  - 配对脚本批次 1000 步：`logs/diag_p5_abl_normal_30.jsonl`
  - 配对脚本批次 2000 步：`logs/diag_p5_abl_normal_2000_30.jsonl`
  - 无脚本 seed-0 批次 1000 步：`logs/diag_p5_p7_30.jsonl`
  - 无脚本 seed-0 批次 2000 步：`logs/diag_p5_p7_2000_30.jsonl`
- 汇总：`logs/diag_maxsteps_ablation_analysis.txt`、`logs/diag_maxsteps_unscripted_analysis.txt`

> 两个批次的区别：配对脚本批次是为了 wall4 消融生成的出生点（较难，1000 步 normal 只有 30%/68%）；
> 无脚本 seed-0 批次是最早 P5+P7 的 30 局（较易，1000 步 63.3%/87.3%）。
> 2000 步分别与各自同局同出生点的 1000 步结果比较。

## 1. 结果

| 批次 | MAX_STEPS | success（5 台全到） | arrived | collisions/局 | steps | 代理 score* |
|---|---|---|---|---|---|---|
| 配对脚本（wall4 消融 baseline） | 1000 | 30.0%（9/30） | 68.0% | 11.13 | 942.6 | 0.283（@1000） |
| 配对脚本 | **2000** | **86.7%（26/30）** | **86.7%** | **9.17** | 1263.7 | 0.420（@2000） |
| 无脚本 seed-0（P5+P7） | 1000 | 63.3%（19/30） | 87.3% | 8.63 | 871.9 | 0.375（@1000） |
| 无脚本 seed-0 | **2000** | **86.7%（26/30）** | **92.0%** | 10.17 | 1076.5 | 0.460（@2000） |

\* 代理 score 的步数项用各自 MAX_STEPS 作分母；若用统一 2000 分母，两批 1000 步分别约 0.378、0.462。
若只看到达/全队成功，2000 步下两个不同出生点批次都达到 **86.7% success**。

## 2. 配对脚本批次（1000 → 2000）

- success 30.0% → **86.7%**（9/30 → 26/30）；arrived 68.0% → 86.7%；collisions 11.13 → 9.17；steps 942.6 → 1263.7。
- 26 个成功局里，**18 局是在 >1000 步后才完成的**（成功步数 min 530、median 1129、max 1927、mean 1150.4）；≤1000 步完成的只有 8 局。
- 说明 1000 步上限截断了一大批本来能完成的局，而不是策略在 1000 步后不会动了。
- 2000 步剩余的 4 个失败局：ep1、ep19、ep26、ep27——
  **全部是 0 台到达、`recovery_events=0`、`first_success_step=-1`**。没有首车到达 → 没有信息素轨迹 → 脱困层不触发 → 5 台在 2000 步内都没能到达；失败车卡死步数均值 614。这是当前算法层的结构性死角。
- 其它 26 局（只要有任何一台先到达）在 2000 步内全部完成 5/5。
- 注意：2000 步运行中失败局持续更久，但成功局到齐即结束，所以平均碰撞反而低于 1000 步（11.13→9.17）。

## 3. 无脚本 seed-0 批次（1000 → 2000）

- success 63.3% → **86.7%**（19/30 → 26/30）；arrived 87.3% → 92.0%；collisions 8.63 → 10.17；steps 871.9 → 1076.5。
- 新增成功的局：ep1、3、4、10、11、16、21、24（+8），其中 ep1 在 1005 步才完成、ep4 1399 步、ep16 1434 步、ep24 1791 步；ep29 从 1000 步成功变为 2000 步失败（1 台到达），这是 Webots 进程级时序非确定性导致的个别翻转，另外部分成功局的步数也有 ±10~20 步差异，但整体趋势非常明显。
- 成功步数中 9/26 局 >1000 步（median 859.5、max 1791、mean 934.4）。
- 剩余 4 个失败局：
  - ep9：0 台到达（no-trail 死角，与配对批次同类）；
  - ep8：3 台到达，2 台未到（一台最终 1.02 m，一台 0.19 m 差 1 cm）；
  - ep26：4 台到达，1 台 0.37 m；
  - ep29：1 台到达（时序翻转局）。
- 碰撞略升（8.63→10.17）来自更多局运行到 1000 步以后。

## 4. 结论

1. **1000 步上限明显偏紧**：两个不同出生点批次在 2000 步下都达到 **86.7% 全队成功**（+56.7pp / +23.3pp）；大量局属于“慢但能成”，只是超过 1000 步。
2. **2000 步下剩余失败不再是时间问题**：
   - 配对批次 4 个失败局全部是 0-arrival、`recovery_events=0`（无首车到达时信息素脱困不触发）；
   - 无脚本批次也主要是 0-arrival / 个别掉队车。
   下一步若继续提 success，应优先修“无轨迹时脱困”（用 P5 已有的 `GoalDistanceField` 测地方向作为无轨迹回退），而不是继续加步数。
3. 代价：平均步数上升（配对 943→1264；无脚本 872→1077），若作业 20% 步数项按固定上限计分，需要权衡 success 与步数。

## 5. 复现命令

```bash
cd nav_rl_project
WEBOTS="/c/Program Files/Webots/msys64/mingw64/bin/webots.exe"

# 配对脚本批次 2000 步（同 wall4 消融 baseline）
NAV_MODE=diagnose NAV_MODEL_PATH=models/p5/best.pt NAV_EVAL_EPISODES=30 \
  NAV_GEODESIC=1 NAV_WALL4_MODE=normal NAV_MAX_STEPS=2000 \
  NAV_EPISODE_SCRIPT=logs/ablation_episodes_30.jsonl \
  NAV_DIAG_PATH=logs/diag_p5_abl_normal_2000_30.jsonl \
  "$WEBOTS" --batch --mode=fast --no-rendering --stdout --stderr worlds/empty.wbt

# 无脚本 seed-0 批次 2000 步
NAV_MODE=diagnose NAV_MODEL_PATH=models/p5/best.pt NAV_EVAL_EPISODES=30 \
  NAV_GEODESIC=1 NAV_WALL4_MODE=normal NAV_MAX_STEPS=2000 \
  NAV_DIAG_PATH=logs/diag_p5_p7_2000_30.jsonl \
  "$WEBOTS" --batch --mode=fast --no-rendering --stdout --stderr worlds/empty.wbt
```
