# 多智能体聚集 + 避障：最终结果与实现说明

- 日期：2026-12-17
- 任务：5 台 e-puck 在 2×2 m 场地内避开 7 面墙，聚集到目标点 `(0, 0.9)`
- **最终解法（2000 步上限，2026-12-17 确认）**：`models/p4/final.pt` + P7 规则层 + `NAV_MAX_STEPS=2000` + wall4 normal + `NAV_GEODESIC=0`；多种子 80 局 **success 93.8%（95% CI 86.2–97.3%）/ arrived 96.8% / collisions 10.65 / steps 1036.8**；同协议参考仓 actor 55.0% / 87.5% / 46.02 / 1270.2（详见 5.7 与 `docs/RESULTS_2000.md`）
- 1000 步口径下最终模型：`models/p1/best.pt`（P1.3 + 4 上 1 下，代理分最佳）；P4 `models/p4/final.pt` 作为替代（success 40%、collisions 9.7、score 0.322）；P5（测地距离势场奖励）30 局下 success/collisions 更好（见 5.3/5.4）
- 最终执行配置：`NAV_RECOVERY=1`、`NAV_FINAL_APPROACH=1`、`NAV_PARK_SLOTS=1`（三个规则层默认开启）；车位为 **4 个上方 + 1 个下方（最后一台专用）**；P7 起最后接近自适应提速、被挡倒车/旋转，上方车位两段式进位
- 规则层优化前 10 局：**30% / 80% / 14.0 / 905 / 0.339**
- 规则层优化后（P7）30 局配对：P1.3 **53.3% / 88.0% / 10.47 / 851.4 / 0.382**，P5 **63.3% / 87.3% / 8.63 / 871.9 / 0.375**（详见 `docs/FAILURE_ANALYSIS.md` 第 6 节）

---

## 1. 系统组成

```
Supervisor（supervisor_manager.py）
  ├─ 5 × e-puck：robot_controller.py 只做传感器上行/动作下行
  ├─ 22 维观测：8 声呐 + 目标偏移 + 朝向 + 时间 3 + 信息素 4 + 最近队友 3 + 到达比例 1
  ├─ 参数共享 SAC：22 → 256 → 256 → 2
  ├─ 墙体隔离的长程信息素扩散场（60×60 自由网格，多源测地 Dijkstra）
  ├─ P1.4 信息素引导脱困（100 步无进展 → 倒车 + 沿场方向前进）
  ├─ P1.5 最后接近（0.18–0.30 m 低速对准目标）
  └─ P1.6 上方车位（目标上方一行 5 个车位，P 控制停入）
```

动作：左右轮归一化速度 ∈[-1,1] × 7.536 rad/s。
成功判定：5 台全部在目标 0.18 m 内保持 3 步；超时 1000 步（32 ms/步 ≈ 32 s）。

---

## 2. 奖励（最终版）

```
r = 10 × (上一步距离 - 当前距离)          # 个体进度
  + 0.6 × [距离 < 0.18]                   # 到达/停留（0.5+0.1）
  - 0.5 × 新碰撞事件
  - 0.01 × 时间
```

团队/最差/分散/近墙/卡死/成功 bonus 的权重全部为 0。
这是 500k 基线使用的奖励形式；更复杂的团队/卡死/近墙组合会让“站着不动”成为局部最优（P0/P1.2 的教训）。

---

## 3. 信息素扩散场

每个到达车的轨迹点是一个信息源，信息素只在自由格子间传播：

```
A_j(t) = max(A_j0 · exp(-(t - t_j)/τ), A_min)
C(x)   = max_j A_j(t) / (1 + (d_geo(x, p_j) / L)^2)
```

- 网格：60×60，覆盖 [-1,1]²；墙按机器人半径膨胀后不可通行；
- `d_geo`：自由格子上的测地距离（多源 Dijkstra，8 邻接且不切墙角）；
- 幅度斜坡：成功轨迹起点 0.2 → 终点 1.0；目标点 5.0；
- `L=0.35 m`、`τ=600 步`、`A_min=0.02`；
- 观测：浓度上升方向的**车身系单位向量**、局部浓度、是否存在成功轨迹；
- 墙边梯度用单侧差分，方向绕墙，不穿墙；
- 任意一台车第一次进入 0.18 m 时立刻回填整条轨迹（stride=5），同一局后来者即可使用。

---

## 4. 三个执行层

| 层 | 触发 | 行为 |
|---|---|---|
| P1.4 脱困 | 100 步没有刷新 best_dist 且 trail=1 | 倒车 20 步，再沿信息素 ascent 转向/前进最多 150 步；前方声呐 >1500 时原地转向 |
| P1.5 最后接近 | 距离 0.18–0.30 m | 低速（0.25）对准目标推进，到 0.18 m 内交还策略 |
| P1.6 上方车位 | 到达后 | 分配最近空位（y=0.93，x=-0.17..0.17），P 控制开过去，<0.02 m 停住 |

三层只覆盖动作，不改变策略网络；覆盖后的动作会存入回放池（训练时也能学）。

---

## 5. 最终 10 局结果与对比

| 方案 | success | arrived | collisions | steps | score |
|---|---|---|---|---|---|
| P0（网格信息素 + 复杂奖励） | 0% | 28% | 4.1 | 1000 | 0.132 |
| 500k 基线（11 维，无信息素） | 10% | 56% | 15.7 | 948 | 0.234 |
| 参考仓 `sac_mid`（修复前观测） | 20% | 68% | 61.5 | 886 | 0.295 |
| 参考仓 `sac_mid`（修复后观测/flags） | 20% | 76% | 52.1 | 889 | 0.326 |
| P1.3 best（无规则层） | 10% | 60% | 24.9 | 948 | 0.250 |
| P1.3 + 脱困 | 10% | 72% | 29.1 | 981 | 0.292 |
| P1.3 + 脱困 + 最后接近（无车位，修复前） | **30%** | 78% | 26.0 | 926 | **0.327** |
| 修复后：5 个上方车位 | 20% | 76% | **13.4** | 935 | 0.317 |
| **车位优化：4 上 + 1 下（最后一台专用）** | **30%** | **80%** | 14.0 | **905** | **0.339** |
| P4 增训 best.pt（200k from P1.3，独立 10 局） | 20% | 74% | 8.6 | 940 | 0.308 |
| P4 增训 final.pt（200k，独立 10 局） | **40%** | 76% | **9.7** | 910 | 0.322 |
| MAPPO（300k 完成：202k 部分 + 98k resume，独立 10 局） | 0% | 28% | 9.2 | 1000 | 0.112 |
| P3 重训（最远车团队奖励 3.0 + alpha 下限 0.01 + 4上1下，300k） | 30% | 62% | 9.6 | 956 | 0.257 |
| P2 重训（带两层，300k） | 0% | 70% | 24.6 | 1000 | 0.280 |
| **P5 测地距离势场奖励（500k，best.pt，独立 10 局）** | 30% | 68% | **8.2** | 907 | 0.291 |
| P5 final.pt（500k 末尾，独立 10 局） | 10% | 62% | 10.5 | 973 | 0.253 |

最终选择 **4 上 + 1 下车位**：最后一台车自动拿下方车位 `(0, 0.75)`，从下方直接进场，不再被 4 台已停车堵住。10 局 success 30% / arrived 80% / collisions 14.0 / steps 905 / score 0.339；剩余 4/5 的最后一台都在 0.76–1.27 m（远掉队），不再是“到附近进不去”。按作业 40% 碰撞权重，14.0 远低于参考仓的 52.1。参考仓修复前（68%/61.5/0.295）是旧观测/旧 flags 的测量，修复后为 76%/52.1/0.326。

**P4 增训**（从 `models/p1/best.pt` 续训 200k，lr 1e-4，RANDOM_STEPS=0，每 20k 10 局 eval，4上1下+三层+最远车 3.0+alpha 下限 0.01）：

- 训练内 10 局 eval 最好 **0.389**（20317 步：success 60%、arrived 90%、collisions 6.7、steps 857）；163469 步 0.383、183792 步 0.359。
- 但独立 10 局验证：`best.pt` 0.308（20%/74%/8.6/940）、`final.pt` 0.322（**40%/76%/9.7**/910）。训练内 eval 的 0.389 是小样本/布局乐观值。
- 代理分没有超过 P1.3+4上1下 的 0.339；但 `final.pt` 的 **success 40% 和 collisions 9.7 更好**（P1.3+slots 是 30%/14.0，arrived 80% vs 76%）。按 40% 碰撞权重可把 `models/p4/final.pt` 作为替代最终模型；按代理分仍保留 P1.3+slots。日志/模型：`logs/p4/`、`models/p4/`、`logs/p4_eval/`、`logs/p4_final_eval/`。

> **MAPPO（部分训练，205k 被系统内存回收停止，未完成 300k）**：3 局 eval 最好 0.250（141568 步：success 33.3%、arrived 60%、collisions 11.7、steps 950）；训练最后 20 局 arrived 0.31、success 0；未做 10 局评估。没有超过 P1.3 + 4上1下 的 0.339。日志/模型在 `logs/mappo/`、`models/mappo/`；按系统提示未自动重启。

训练曲线：`logs/p1/training_curves.png`（P1.3，500k 步；最终评估叠加了三个规则层）。

### 5.1 代码审查后的修复（只改我们自己的代码）

10 局结果：`logs/p1_fixed_eval/eval_standalone.csv`；参考仓重测：`logs/ref_fixed_eval/eval_reference.csv`。

1. 车位停止条件：只有“距车位 <0.015 m **且** 距目标 <0.18 m”才停；修掉了停在 0.187–0.201 m 后被脱困/最后接近永久跳过的问题。
2. reset 声呐：先清 `self.sonar` 并 flush 上一局旧包，再 `supervisor.step`，最后 `_read_obs` 读本局新包（旧代码 step 后 flush 导致首帧沿用上一局声呐）。
3. 出生避墙：用墙矩形（含 wall4 旋转）+ 机器人半径 + 0.015 m 余量做点到 OBB 距离，fallback 取 300 次中最好的候选。
4. 前方声呐阈值：脱困 1500→300、最后接近 1000→250、车位 2000→400（raw≈2.5/2.8/1.9 cm）。
5. `run_reference_eval` 强制关闭脱困/最后接近/车位/停车锁存，参考对比不再被规则层覆盖。
6. `BINARIZE_SONAR` 改为参考仓同样的 0..1023→[-1,1] 再按 0.6 二值化 ±1。
7. `REFERENCE_OBS` 的 dy 改为 `0.9 - y/0.97`（原先 `(0.9-y)/0.97` 有约 0.0278 偏移）。

修复没有重训模型；修复前后 success/arrived 基本不变，collisions 14.7→13.4、steps 937→935，说明这些 bug 是真实缺陷但剩余瓶颈仍是远掉队。

### 5.2 4 上 + 1 下车位与后续实验（2026-12-15）

- **车位优化**：4 个上方车位（`y=0.93`，`x=-0.15,-0.05,0.05,0.15`）+ 1 个下方车位 `(0, 0.75)`。前 4 台到达车停上方，第 5 台自动拿下方车位，从下方直接进场。10 局：success 30%、arrived 80%、collisions 14.0、steps 905、score 0.339（`logs/p1_slots2_eval/`）。剩余 4/5 的最后一台在 0.76–1.27 m，不再是“到附近进不去”。
- **连续场跟随实验（失败，已回退）**：把脱困阶段 2 改成连续沿信息素 ascent 直到到达，10 局 success 10%、arrived 50%、collisions 16.4、score 0.212；`recovery_events` 平均 72，梯度在轨迹上震荡。日志保留在 `logs/p1_continuous_eval/`；代码已回退到 150 步占空比版。
- **P3 训练（完成，未超过最终版）**：`REWARD_TEAM_WORST_SCALE=3.0`（最远车距离进度作为团队奖励）+ `ALPHA_MIN=0.01`（防止温度塌缩）+ 4 上 1 下车位 + 三个规则层（训练/评估一致），300k 步、25k 随机预热；日志 `logs/p3/`、模型 `models/p3/`。
  - 训练最后 20 局：return 204.3、arrived 0.85、success 0.35、collisions 11.6，alpha 稳定在 0.01；
  - 3 局 eval 最好：success 66.7%、arrived 93.3%、collisions 6.3、steps 808、score 0.412（286407 步）；
  - **10 局 eval：success 30%、arrived 62%、collisions 9.6、steps 956、score 0.257**（`logs/p3_eval/`）；有两局 0 台到达。
  - 10 局没有超过 P1.3 + 4上1下车位的 0.339，因此最终仍用 P1.3 模型；P3 作为消融/失败实验保留。
- **MAPPO（已实现，自检通过，待 P3 评估后训练 300k）**：
  - `controllers/supervisor_manager/mappo.py`：共享 Actor（22 维局部观测）+ 集中 Critic（5×22=110 维联合观测，团队奖励均值）+ PPO（GAE λ=0.95、clip 0.2、epochs 10、minibatch 256、entropy 0.01、lr 3e-4）。
  - 训练：`NAV_MODE=train_mappo NAV_MAX_TRAIN_STEPS=300000 NAV_LOG_DIR=logs/mappo NAV_MODEL_DIR=models/mappo`；日志 `logs/mappo/`、模型 `models/mappo/`。
  - 评估：`NAV_MODE=eval NAV_MODEL_PATH=models/mappo/best.pt NAV_EVAL_EPISODES=10`；`run_eval` 检测到 checkpoint 没有 `critic_target` 会自动只加载 actor（也可用 `NAV_ACTOR_ONLY=1` 强制）。
  - 与 SAC 共用同一个 `EpuckEnv`、22 维观测、简化奖励 + 最远车团队奖励 3.0、4 上 1 下车位和三个规则层；训练/评估一致。
  - **完成 300k（202k 部分 + 98k resume）**：第一次到 205,240 步被系统内存回收停止；之后从 `step_202240.pt` resume 到 300k。3 局 eval 最好 **0.293**（280,832 步：33.3%/73.3%/17.0/1000）；**独立 10 局 0%/28%/9.2/1000/0.112**；最后 20 局 arrived 0.35、success 0.05；多局 0 台到达，不稳定。MAPPO 不是最终模型；日志/模型在 `logs/mappo_resume/`、`models/mappo_resume/`。

### 5.3 P5：墙感知测地距离势场奖励（2026-12-16）

**动机**：原奖励用直线距离进度，车朝墙走也会“距离下降”，策略容易顶墙；用规划算法算出绕墙最短路径的测地距离场 `d_geo`，把奖励精确化为沿最短路径的进度。

**实现**：
- 新增 `controllers/supervisor_manager/distance_field.py`：60×60 网格、墙按机器人半径膨胀后不可通行、每局 `reset` 后按随机墙位从目标点跑 Dijkstra（8 邻接、不切墙角），得到每个格子的 `d_geo`（m）；5 台车共享同一场，只在训练奖励中使用。
- 奖励（势能差，非一次性格子奖励）：
  ```
  r = 10 × (d_geo_prev - d_geo_curr)          # Φ(s')-Φ(s)，Φ=-d_geo，来回抵消不刷分
    + 3.0 × (max d_geo_prev - max d_geo_curr)  # 最远车团队进度（同样用测地距离）
    - 0.05 × clip((0.07 - wall_clearance)/0.07, 0, 1)  # 离墙 <7cm 线性扣分
    + 0.6 × [距离 < 0.18]
    - 0.5 × 新碰撞事件 - 0.01
  ```
- 时间特征 `no_progress` / `regret` 也改用 `d_geo`；观测仍是 22 维，网络结构不变。
- 开关：默认 `NAV_GEODESIC=0`（保持 P1.3 原行为）；P5 训练/评估用 `NAV_GEODESIC=1`，设 `NAV_WALL_CLEARANCE_PENALTY` 调近墙惩罚权重。
- 单测：无墙时测地距离≈直线距离；横墙前方点会正确绕行（1.105 m → 1.424 m）；Webots 无渲染 20 步 smoke 通过。

**训练与评估**（从零 500k 步、25k 随机预热、4上1下+三层、每 20k 3 局 eval，日志 `logs/p5/`、模型 `models/p5/`）：
- 训练内 3 局 eval 最好 **0.445**（245,446 步：success 100%、arrived 100%、collisions 7.0、steps 773）；另有 389,652 步 0.426（100%/100%/14.0）。`best.pt` 即 245k。
- **独立 10 局**：
  - `best.pt`：success **30%**、arrived **68%**、collisions **8.2**、steps 907、score **0.291**（`logs/p5_eval_best/`）；
  - `final.pt`：10%/62%/10.5/973/0.253（`logs/p5_eval_final/`）；
  - `step_389652.pt`：30%/66%/12.6/928/0.278（`logs/p5_eval_389/`）；
  - `step_224855.pt`：10%/66%/14.0/997/0.265（`logs/p5_eval_224/`）。
- 结论（10 局）：代理分 0.291 未超过 P1.3+4上1下 的 0.339（arrived 68% < 80%）；但 collision 8.2 是所有 SAC 独立 10 局里最低的。
- **30 局配对诊断（2026-12-17，同墙位/同出生点，`NAV_MODE=diagnose`）**：P5 **46.7% / 81.3% / 8.07 / 885.5 / 0.348**，P1.3 **40.0% / 84.0% / 10.90 / 879.8 / 0.360**；P5 的 success 与碰撞更好，P1.3 的 arrived 与代理分略高，两者很接近；10 局里 P5 偏低主要是小样本 + ep9 全队 0 到达。失败车辆分析见 `docs/FAILURE_ANALYSIS.md`：所有失败车都出生在 y<0.2 的下半场（上半场 0/61 失败），右下区失败率约 51–54%；环境几何上 120×120 保守膨胀网格下 30/30 局所有出生点/终点位置均可达，不是环境不可完成。P5 仍不替换最终模型，作为奖励设计消融/替代保留。

### 5.4 P7 规则层优化（2026-12-17）

不重训模型，只改规则层（默认开启）：最后接近按距离自适应提速（0.25→0.55/0.25 插值）、被挡时倒车+旋转循环、上方车位两段式进位（先到 y=0.81 再垂直进位）、避免把已到达车顶出 0.18 m。30 局同种子配对复测：

| 模型 | 版本 | success | arrived | collisions | steps | 代理 score |
|---|---|---|---|---|---|---|
| P1.3 | 旧规则 | 40.0% | 84.0% | 10.90 | 879.8 | 0.360 |
| P1.3 | **P7** | **53.3%** | **88.0%** | **10.47** | **851.4** | **0.382** |
| P5 | 旧规则 | 46.7% | 81.3% | 8.07 | 885.5 | 0.348 |
| P5 | **P7** | **63.3%** | **87.3%** | 8.63 | **871.9** | **0.375** |

P1 新增成功 6 局（失 2 局远掉队）、P5 新增成功 5 局且无丢失；近终点失败车 P1 6→1、P5 9→5，到达后丢 1→0。远掉队（最终 ≥0.60 m：P1 15、P5 11）和无首车到达时信息素脱困不触发（P5 ep9）仍是主要剩余问题。日志：`logs/diag_p1_p7_30.jsonl`、`logs/diag_p5_p7_30.jsonl`、`logs/diag_p7_analysis.txt`。

### 5.5 右下角斜墙 wall4 消融（P5+P7，30 局严格配对）

同一套墙位/出生点下（`NAV_EPISODE_SCRIPT`，两臂 30/30 完全一致）：

| wall4 模式 | success | arrived | collisions | steps | 代理 score |
|---|---|---|---|---|---|
| normal（原始 30° 斜墙） | 30.0% | 68.0% | 11.13 | 942.6 | 0.283 |
| flat（压平 yaw=0） | 30.0% | 68.0% | **7.17** | 928.3 | 0.286 |
| remove（删除） | 33.3% | 69.3% | **7.53** | 922.9 | **0.293** |

wall4 主要是碰撞来源（压平/删除碰撞降约 3.6–4.0/局），success/arrived 只有 0~+1 局变化；远掉队仍占失败主体。详见 `docs/WALL4_ABLATION.md`。

### 5.6 时间上限消融：MAX_STEPS 1000 → 2000（P5+P7，30 局）

| 批次（同局出生点/墙位） | MAX_STEPS | success | arrived | collisions | steps |
|---|---|---|---|---|---|
| 配对脚本（wall4 消融 baseline） | 1000 | 30.0% | 68.0% | 11.13 | 942.6 |
| 配对脚本 | 2000 | **86.7%** | **86.7%** | 9.17 | 1263.7 |
| 无脚本 seed-0（P5+P7 原 30 局） | 1000 | 63.3% | 87.3% | 8.63 | 871.9 |
| 无脚本 seed-0 | 2000 | **86.7%** | **92.0%** | 10.17 | 1076.5 |

两个不同出生点批次在 2000 步下都达到 86.7% 全队成功；配对批次 26 个成功局里 18 局超过 1000 步才完成（最晚 1927 步）。剩余失败主要是 0 台到达、`recovery_events=0` 的 no-trail 死角（无首车到达→信息素脱困不触发）。详见 `docs/MAXSTEPS_ABLATION.md`。

### 5.7 2000 步上限权重选优与参考仓公平对比（2026-12-17）

同一 seed-0 的 30 局墙位/出生点，`NAV_MAX_STEPS=2000`，P7 规则开启（参考仓关闭规则，用自身 11 维参考观测）：

| 方法 | success | arrived | collisions/局 | steps |
|---|---|---|---|---|
| **P4 final + P7 规则（2000 步最优权重）** | **96.7%（29/30）** | **99.3%** | **9.83** | **1033.0** |
| P5 best + P7 规则 | 86.7% | 92.0% | 10.17 | 1076.5 |
| P1.3 best + P7 规则 | 83.3% | 96.7% | 12.73 | 1135.2 |
| 参考仓 actor（无规则） | 63.3% | 90.7% | 46.93 | 1163.5 |
| P4 final 纯策略（关闭规则） | 13.3% | 42.7% | 44.43 | 1845.3 |

- 2000 步上限下最优权重是 **`models/p4/final.pt`**；唯一失败局 ep9 为 4 台到达、car1 停在 0.222 m。
- **多种子复核（seed 0 的 30 局 + seed 1–5 各 10 局，共 80 局/方法）**：P4 final + P7 规则 **success 93.8%（75/80，95% CI 86.2–97.3%）/ arrived 96.8% / collisions 10.65 / steps 1036.8**；参考仓 actor 55.0%（44/80，95% CI 44.1–65.4%）/ 87.5% / 46.02 / 1270.2。配对 80 局中 P4-only 成功 33 局、ref-only 2 局；碰撞 67/80 局 P4 更低。确认 90%+ 级别，选定为最终解法（数据 `logs/multiseed/`、`logs/multiseed_summary.txt`）。
- 公平性：完整系统（含手写执行层）明显优于参考仓；但若双方都关闭手写规则做纯策略对比，我们的 P4 网络单独只有 13.3%，不如参考仓 63.3% —— 因为 P4/P1 训练时规则层一直开启，纯网络未学会独立导航。详见 `docs/RESULTS_2000.md`。

---

## 6. 行为观察与局限

- 第一台车通常在 100–300 步内到达，信息素轨迹随即出现；
- 3–4 台车经常在 0.03–0.18 m 内聚集，上方车位让它们排成一行停住，碰撞显著下降；
- 剩余失败主要是 **0.6–1.3 m 的远掉队**：它们能看到信息素方向，但 1000 步内不一定被脱困层带到 0.30 m 内；
- α 自动调温在 30k–60k 步内降到 0.001 量级，探索减少；25k 随机预热和规则层提供了结构化探索；
- 规则层（脱困/最后接近/车位）是手写的执行层，策略仍是 22 维 SAC；如果作业要求“纯 RL”，可以用 `NAV_RECOVERY=0 NAV_FINAL_APPROACH=0 NAV_PARK_SLOTS=0` 复现纯策略结果（约 0.25）。

---

## 7. 运行方式

```bash
cd ".../nav_rl_project"
WEBOTS="/c/Program Files/Webots/msys64/mingw64/bin/webots.exe"

# 10 局评估（默认启用三个规则层和上方车位）
NAV_MODE=eval NAV_MODEL_PATH=models/p1/best.pt NAV_EVAL_EPISODES=10 "$WEBOTS" \
  --batch --mode=fast --no-rendering --stdout --stderr worlds/empty.wbt

# GUI
# 双击 run_gui.bat（已设置 NAV_MODEL_PATH=models/p1/best.pt、NAV_PARK_SLOTS=1）

# 纯策略消融
NAV_MODE=eval NAV_MODEL_PATH=models/p1/best.pt NAV_EVAL_EPISODES=10 \
  NAV_RECOVERY=0 NAV_FINAL_APPROACH=0 NAV_PARK_SLOTS=0 "$WEBOTS" \
  --batch --mode=fast --no-rendering --stdout --stderr worlds/empty.wbt

# 参考仓对比（关闭规则层）
NAV_MODE=eval_ref NAV_REFERENCE_OBS=1 NAV_REF_EPISODES=10 \
  NAV_RECOVERY=0 NAV_FINAL_APPROACH=0 NAV_PARK_SLOTS=0 "$WEBOTS" \
  --batch --mode=fast --no-rendering --stdout --stderr worlds/empty.wbt
```

---

## 8. 关键文件

| 文件 | 说明 |
|---|---|
| `controllers/supervisor_manager/supervisor_manager.py` | 环境、观测、奖励、训练/评估、三层规则 |
| `controllers/supervisor_manager/pheromone.py` | 墙体隔离测地信息素场 |
| `controllers/supervisor_manager/distance_field.py` | P5 墙感知目标测地距离场（Dijkstra） |
| `controllers/supervisor_manager/config.py` | 所有参数（奖励/信息素/规则层） |
| `models/p5/best.pt` | P5 测地势场奖励最佳模型（未选为最终模型） |
| `logs/p5/`、`logs/p5_eval_best/` 等 | P5 训练日志、3 局 eval 与独立 10 局评估 |
| `models/p1/best.pt` | 最终模型（P1.3） |
| `docs/P1_diffusion_field_plan.md` | 信息素/脱困/最后接近/车位的设计与实验记录 |
| `logs/p1/training_curves.png` | 训练曲线 |
| `logs/p1_fixed_eval/eval_standalone.csv` | 修复后 10 局评估（20%/76%/13.4/935/0.317） |
| `logs/ref_fixed_eval/eval_reference.csv` | 修复后参考仓 10 局（20%/76%/52.1/889/0.326） |
| `docs/CODE_REVIEW.md` | 代码审查 19 条问题与修复记录 |
| `docs/FAILURE_ANALYSIS.md` | P1.3 vs P5 30 局配对诊断、失败车共性与环境可达性分析；第 6 节 P7 规则优化 |
| `docs/WALL4_ABLATION.md` | 右下角斜墙 wall4 压平/删除消融（P5+P7，30 局严格配对） |
| `docs/MAXSTEPS_ABLATION.md` | MAX_STEPS 1000→2000 时间上限消融（P5+P7，脚本/无脚本两批各 30 局） |
| `docs/RESULTS_2000.md` | 2000 步上限权重选优：**P4 final 最佳**（96.7% success）+ 参考仓公平对比 + 纯策略对照 |
| `logs/diag_p1_30.jsonl`、`logs/diag_p5_30.jsonl` | 30 局逐车诊断数据（`NAV_MODE=diagnose`） |
| `logs/diag_failure_features.png`、`logs/diag_*_trajectories.png` | 失败特征图与逐局轨迹图 |
| `tools/analyze_diagnose.py`、`tools/plot_diagnose.py` | 诊断分析与绘图脚本 |
| `runs/500k_baseline/` | 500k 基线归档 |
| `runs/p1_wall_only/`、`runs/p1_ramp_failed/` | 失败实验归档 |

---

## 9. 后续可做

- 远掉队：目标点常驻信息源（从开局就有绕墙目标方向）、更长/更强的脱困、成功轨迹优先回放或 BC；
- 探索：α 下限或更负的 target_entropy；
- 多智能体对比：MAPPO + 集中 critic + 信息素观测；
- 停车：上方车位已实现；可进一步做两排/让位规则，降低 0.08 m 间距的拥挤。
