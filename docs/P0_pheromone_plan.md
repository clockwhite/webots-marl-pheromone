# P0：基于信息素的群体感知方案（设计与实施计划）

- 文档日期：2026-11-30
- 状态：**P0 代码已实现；冒烟、信息素单元测试、22 维短训练已通过；300k 正式训练待运行**
- 范围：P0（吸引信息素 + 时间特征 + 最近队友/到达比例），22 维观测，SAC 重训
- 不包含：负信息素（P1）、停车位规则层（P2/评估层）、传感器参数修改、A* 路径规划

---

## 0. 目标

在保留“RL 自己决策”的前提下，让 5 台车通过**环境中的共享信息素**获得跨个体的信息：

1. 第一个成功的车把整条可行路径留在信息素网格里；
2. 后面的车（包括卡在死角的那台）能从局部观测里闻到梯度，学会跟随；
3. 每台车还能从时间特征里知道自己“很久没进步”；
4. 最近队友和到达比例提供轻量群体态势，避免互撞、知道还有几台没到。

**核心判断**：参数共享只是共享策略权重，不是通信；跨个体信息必须通过信息素、显式消息或 Supervisor 的全局摘要。本方案用信息素 + 轻量全局摘要，不引入 A* 或动作覆盖。

---

## 1. 当前基线

| 模型 | 全到达成功率 | 平均到达比例 | 每局碰撞 | 平均步数 |
|---|---|---|---|---|
| 我们的 500k 基线（425k 最优） | 10%（1/10） | 56% | 15.7 | 948 |
| 参考仓 `sac_mid` actor | 20%（2/10） | 68% | 61.5 | 886 |

P0 的验收目标（10 局评估）：

- 全到达成功率 ≥ 20%；
- 平均到达比例 ≥ 65%；
- 每局碰撞 ≤ 20；
- 平均步数 ≤ 900；
- 卡死事件数和首次到达步数相对基线下降。

---

## 2. 设计原则

1. **不改变本地控制**：声呐、目标偏移、朝向这 11 维保持原样；策略仍用左右轮速度控制。
2. **信息素是环境的一部分**：和声呐一样是观测，不是规则层覆盖动作。
3. **每局重置**：墙每局随机，上一局的信息素路径可能撞墙，所以信息素网格每局清零。
4. **不为信息素硬写奖励**：到达奖励是最终信号，让策略自己学“跟随梯度→到达”。
5. **先做最小闭环**：P0 只做吸引信息素；负信息素、BC、通信留到 P1/P2。
6. **不改传感器参数**：`distance_sensor_numberOfRays` 保持默认 1。

---

## 3. 信息素机制

### 3.1 网格

| 参数 | 值 | 说明 |
|---|---|---|
| 覆盖范围 | `x,y ∈ [-1, 1]` | 2×2 场地 |
| 网格尺寸 | 50 × 50 | 每格 0.04 m |
| 数据结构 | `float32[50, 50]` | 单张吸引信息素网格 |
| 重置 | 每局 `reset()` 清零 | 墙每局变化 |

### 3.2 沉积

| 事件 | 沉积量 | 说明 |
|---|---|---|
| 普通移动 | `0.02 / 步` | 所有车在所在格留下弱痕迹，形成搜索轨迹 |
| **首次到达回填** | `1.0 / 路径点` | **任意一台车第一次进入 0.18 m 时**，立刻回填它整条轨迹 |
| 全队成功加强 | `1.0 / 路径点` | 5 台全到后额外加强一次（可选） |
| 目标点 | `5.0` | 在目标格额外加强 |
| 上限 | `clip(G, 0, 10)` | 防止数值爆炸 |

**首次到达回填**是核心：不是等 5 台全到（那时 episode 已经结束），而是第一台车到达时就把它从出生到目标的整条轨迹加强，让**同一局里**后面掉队的车能立刻闻到路线。

路径点每隔 `2` 步取样一次，避免同一格重复堆积。

### 3.3 衰减与扩散

| 参数 | 值 | 说明 |
|---|---|---|
| 衰减 | `G *= 0.995 / 步` | 约 140 步衰减一半 |
| 扩散 | 每 5 步做一次 3×3 模糊，`G = 0.8G + 0.2·blur(G)` | 让信息素“飘”出几个格子，弥补 7 cm 传感器 |
| 裁剪 | `clip(G, 0, 10)` | 保持数值稳定 |

扩散很重要：没有扩散，信息素只存在于走过的格子里，局部观测几乎闻不到；扩散后梯度可以在 10–20 cm 外被感知。

### 3.4 观测特征

每台车在所在格取：

- **局部浓度**：3×3 邻域最大值 / `PHEROMONE_CONC_NORM`（1.0），clip 到 [0,1]；
- **世界系梯度**：中央差分
  - `gx = G[r, c+1] - G[r, c-1]`
  - `gy = G[r+1, c] - G[r-1, c]`
  - 除以 `PHEROMONE_GRAD_NORM`（1.0），clip 到 [-1,1]；
- **车身系梯度**：用当前朝向 `θ` 把世界系梯度转成车身系
  - `body_x = cosθ·gx + sinθ·gy`
  - `body_y = -sinθ·gx + cosθ·gy`

车身系更适合直接映射到左右轮动作。

### 3.5 成功轨迹记录

- 每台车每步 `trajectory[i].append((x, y))`；
- **任意一台车第一次进入目标半径时**，立刻回填它的轨迹：
  ```python
  newly_arrived = (dist < ARRIVE_RADIUS) & (~arrived_once)
  for i in where(newly_arrived):
      pheromone.deposit_path(trajectory[i], amount=1.0, stride=2)
      arrived_once[i] = True
  if any(newly_arrived):
      pheromone.deposit(goal, amount=5.0)
      success_trail_exists = True
  ```
- 这样可以保证第一台成功车留下的路线在**同一局内**就被其他车感知；全队成功时再加强一次只是收尾，不是主要机制。

---

## 4. 观测空间：22 维

| 索引 | 名称 | 计算 | 范围 |
|---|---|---|---|
| 0–7 | `sonar` | `ps_i / 4095` | [0,1] |
| 8 | `goal_dx` | `(goal_x - x) / 0.97` | 约 [-2,2] |
| 9 | `goal_dy` | `(goal_y - y) / 0.97` | 约 [-2,2] |
| 10 | `heading` | `wrap_to_pi(yaw) / π` | [-1,1] |
| 11 | `no_progress` | `min(no_progress_steps / 100, 1)` | [0,1] |
| 12 | `regret` | `clip((dist - best_dist) / 0.5, 0, 1)` | [0,1] |
| 13 | `displacement` | `clip(最近 50 步位移 / 0.1, 0, 1)` | [0,1] |
| 14 | `phero_gx_body` | 车身系信息素梯度 x | [-1,1] |
| 15 | `phero_gy_body` | 车身系信息素梯度 y | [-1,1] |
| 16 | `phero_conc` | 3×3 局部最大浓度 / 1.0 | [0,1] |
| 17 | `trail_exists` | 本局是否已有成功轨迹 | {0,1} |
| 18 | `mate_dx_body` | 最近队友相对位置 x（车身系）/ 0.5 | [-1,1] |
| 19 | `mate_dy_body` | 最近队友相对位置 y（车身系）/ 0.5 | [-1,1] |
| 20 | `mate_dist` | 最近队友距离 / 0.5 | [0,1] |
| 21 | `arrived_frac` | 已到达车数 / 5 | [0,1] |

### 4.1 时间特征

每台车维护：

- `best_dist`：本局到达过的最近距离；
- `no_progress_steps`：连续多少步没有刷新 `best_dist`（刷新条件 `dist < best_dist - 0.01`）；
- `position_history`：最近 50 步位置（deque）。

`regret` 表示当前距离比历史最好差多少；如果它一直为 0 且 `no_progress` 增长，说明车在停留或绕圈。

### 4.2 队友特征

- 最近队友：在其他 4 台车里取欧氏距离最小的一台；
- 相对位置转到车身系，除以 0.5 后 clip；
- 距离除以 0.5 后 clip 到 [0,1]；
- 没有队友时填 0（本任务固定 5 台，不会发生）。

### 4.3 到达比例

`arrived_frac = count(dist < ARRIVE_RADIUS) / 5`。它让策略知道还有几台没到，配合团队奖励决定是否等待/汇合。

---

## 5. 奖励与终止（P0 不变）

保持当前奖励结构：

```
个体进度        10 × (prev_dist - dist)
团队平均进度     5 × (mean_prev - mean_dist)
最差一台进度     5 × (max_prev - max_dist)
到达/停留        +0.6 × (dist < 0.18)
碰撞            -2.0 × 新碰撞事件
近墙            -0.02 × 8 路归一化声呐之和
分散            -0.02 × std(dist)
时间            -0.02 / 步
卡死            -0.5（两轮同向指令但 10 步位移 < 1 cm）
成功            +20 × (1 - steps / 1000)
```

终止：

- 成功：5 台全部在 0.18 m 内保持 3 步；
- 超时：1000 步。

P0 **不**加“跟随信息素”的额外奖励，避免奖励和数据双重引导，先看纯观测特征的效果。

---

## 6. 训练配置

| 参数 | 值 |
|---|---|
| 算法 | 参数共享 SAC（不变） |
| 观测维度 | **22** |
| 动作维度 | 2 |
| 训练步数 | 300,000 环境步 |
| 随机预热 | 10,000 |
| 评估 | 每 20,000 步，3 局 |
| 保存 | 每 20,000 步；按评估分保存 `best.pt` |
| 回放池 | 300,000 |
| batch | 256 |
| γ / τ / lr | 0.99 / 0.005 / 3e-4 |
| 网络 | 22 → 256 → 256 → 2；双 Q 256 |
| 日志/模型 | 建议单独目录，如 `logs/p0/`、`models/p0/` |

**必须从头训练**：现有 425k checkpoint 的第一层是 11 维输入，不能直接加载到 22 维网络。

可选加速：把 425k Actor 前 11 列输入权重拷到新网络的前 11 列，新增 11 列随机初始化，再微调。P0 先不启用，保证实验干净。

---

## 7. 代码改动清单

### 新增 `controllers/supervisor_manager/pheromone.py`

```python
class PheromoneGrid:
    def __init__(self, size=50, half_extent=1.0): ...
    def reset(self): ...
    def deposit(self, x, y, amount): ...
    def deposit_path(self, path, amount, stride=2): ...
    def decay(self, factor): ...
    def diffuse(self, alpha): ...
    def local_features(self, x, y):
        """return (gx_world, gy_world, concentration)"""
```

### `config.py`

新增：

```python
# --- Pheromone ---
PHEROMONE_SIZE = 50
PHEROMONE_HALF_EXTENT = 1.0
PHEROMONE_DECAY = 0.995
PHEROMONE_STEP_DEPOSIT = 0.02
PHEROMONE_SUCCESS_DEPOSIT = 1.0
PHEROMONE_GOAL_DEPOSIT = 5.0
PHEROMONE_DIFFUSE_EVERY = 5
PHEROMONE_DIFFUSE_ALPHA = 0.2
PHEROMONE_MAX = 10.0
PHEROMONE_CONC_NORM = 1.0
PHEROMONE_GRAD_NORM = 1.0

# --- New observation features ---
OBS_DIM = 22
NO_PROGRESS_NORM = 100.0
REGRET_NORM = 0.5
DISPLACEMENT_WINDOW = 50
DISPLACEMENT_NORM = 0.1
MATE_DIST_NORM = 0.5
```

### `supervisor_manager.py`

- `EpuckEnv.__init__`：创建 `self.pheromone = PheromoneGrid(...)`；`self.trajectories`、`self.best_dist`、`self.no_progress_steps`、`self.position_history_50`。
- `reset()`：重置上述状态和信息素网格。
- `step()`：
  1. 读位置/距离；
  2. 记录轨迹；
  3. 普通沉积 + 衰减 + 定期扩散；
  4. 更新 `best_dist` / `no_progress` / 50 步位移；
  5. 成功时回填轨迹 + 目标点，设置 `success_trail_exists`；
  6. 计算新观测特征。
- `_read_obs()`：在原有 11 维后追加 11 维。
- `evaluate()`：返回值增加 `first_success_step`、`stuck_events` 等指标（可选）。
- `train()`：CSV 增加 `first_success_step`、`stuck_events`、`arrived_frac` 已有。
- `run_reference_eval()`：参考仓 actor 是 11 维，必须单独用 `REF_OBS_DIM = 11`，不要受 `OBS_DIM=22` 影响。

### 训练日志新增字段

- `first_success_step`：本局第一台车进入 0.18 m 的步数，-1 表示没有；
- `stuck_events`：本局触发 `no_progress > 100` 的独立事件数；
- `recovered`：曾经卡死后又成功到达的车数（可选）。

### 文档/脚本

- `README.md`：更新观测空间、信息素说明、训练命令；
- `run_gui.bat`：训练完成后把 `NAV_MODEL_PATH` 指向 P0 的 `models/p0/best.pt`；
- `tools/plot_training.py`：增加 first_success_step / stuck_events 面板（可选）。

---

## 8. 核心伪代码

```python
# reset
self.pheromone.reset()
self.trajectories = [[] for _ in range(NUM_ROBOTS)]
self.best_dist = np.full(NUM_ROBOTS, np.inf)
self.no_progress = np.zeros(NUM_ROBOTS, dtype=int)
self.pos50 = deque(maxlen=50)
self.success_trail_exists = False

# step
positions = [robot.getPosition()[:2] for robot in self.robots]
for i, p in enumerate(positions):
    self.trajectories[i].append(p)
    self.pheromone.deposit(p[0], p[1], PHEROMONE_STEP_DEPOSIT)

self.pheromone.decay(PHEROMONE_DECAY)
if self.steps % PHEROMONE_DIFFUSE_EVERY == 0:
    self.pheromone.diffuse(PHEROMONE_DIFFUSE_ALPHA)

for i in range(NUM_ROBOTS):
    if distances[i] < self.best_dist[i] - 0.01:
        self.best_dist[i] = distances[i]
        self.no_progress[i] = 0
    else:
        self.no_progress[i] += 1

newly_arrived = (distances < ARRIVE_RADIUS) & (~self.arrived_once)
if np.any(newly_arrived):
    for i in np.where(newly_arrived)[0]:
        self.pheromone.deposit_path(
            self.trajectories[i], PHEROMONE_ARRIVAL_DEPOSIT, stride=2
        )
    self.pheromone.deposit(GOAL_X, GOAL_Y, PHEROMONE_GOAL_DEPOSIT)
    self.arrived_once[newly_arrived] = True
    self.success_trail_exists = True

# observation per robot
gx, gy, conc = self.pheromone.local_features(x, y)
bx, by = world_to_body(gx, gy, heading_rad)
mate = nearest_teammate(i, positions)
mate_bx, mate_by = world_to_body(mate.dx, mate.dy, heading_rad)
obs = np.concatenate([
    sonar_norm, [goal_dx, goal_dy, heading_norm],
    [no_progress/100, regret, displacement],
    [bx, by, conc, success_trail_exists],
    [mate_bx, mate_by, mate_dist],
    [arrived_frac],
])
```

---

## 9. 验证与验收

### 9.1 单元/冒烟

1. **纯 Python 测试 PheromoneGrid**：沉积、衰减、扩散、梯度方向、边界裁剪；
2. **Webots smoke**：随机动作 100 步，打印 22 维观测范围，确认无 NaN、信息素特征在 [0,1]/[-1,1]；
3. **短训练**：1 局 + 1 次评估，确认 22 维网络、回放池、`learn()`、保存都正常；
4. **成功回填测试**：用 `NAV_SMOKE_ACTION=park` 把 5 台车放到目标附近，确认成功后信息素网格出现路径/目标沉积。

### 9.2 正式训练

- 300k 步，headless，约 1–1.5 小时；
- 每 20k 评估一次，保存 `best.pt`；
- 训练曲线：return、arrived_frac、success_rate、collisions、first_success_step、stuck_events。

### 9.3 验收指标（10 局评估）

| 指标 | 基线 425k | P0 目标 |
|---|---|---|
| 全到达成功率 | 10% | ≥ 20% |
| 平均到达比例 | 56% | ≥ 65% |
| 每局碰撞 | 15.7 | ≤ 20 |
| 平均步数 | 948 | ≤ 900 |
| 首次到达步数 | — | 相对基线下降 |
| 卡死事件数 | — | 相对基线下降 |

如果 P0 没有改善，先检查：

- 信息素特征是否一直被策略忽略（训练后看梯度/浓度与动作的相关性）；
- 沉积/扩散量是否太小或太大；
- 是否要加 P1 的负信息素或成功经验优先回放。

---

## 10. 对比实验

训练完成后，用同一套 10 局评估协议对比：

1. P0（22 维，信息素 + 时间 + 队友/到达比例）；
2. 500k 基线（11 维，已归档）；
3. 参考仓 `sac_mid`（已实测，20% 成功 / 68% 到达 / 61.5 碰撞）。

报告里重点回答：

- 信息素是否缩短了“第一台成功→其余车到达”的时间？
- 卡死车在出现成功轨迹后是否更容易脱困？
- 碰撞数是否因为“跟随已通路径”而下降？
- 到达比例和步数是否改善？

---

## 11. 风险与缓解

| 风险 | 缓解 |
|---|---|
| 早期回报很负（卡死/时间惩罚） | 以 `arrived_frac`、`first_success_step`、`success` 为准，不看 return 绝对值；短训练已出现 return≈-314、eval arrived=0.2 的未训练状态 |
| 早期没有成功车 → 没有信息素 | 保留随机探索；前 10k 步随机预热；可选用 425k 前 11 列权重热启动 |
| 策略过度依赖信息素 | 信息素只在成功后出现；保留声呐/时间特征；评估时也观察无信息素场景 |
| 信息素数值爆炸/NaN | `clip(G, 0, 10)`；观测归一化；扩散核归一化 |
| 扩散太强导致梯度模糊 | 先 `α=0.2`，每 5 步一次；根据 smoke 调 |
| 参考仓评估被 22 维影响 | `run_reference_eval` 单独用 11 维 actor/观测 |
| 训练变慢 | 网格更新是 50×50 numpy，开销很小；主要成本仍是 SAC 更新 |
| 成功轨迹质量一般 | P1 加负信息素/成功经验优先回放；必要时过滤碰撞过多的成功轨迹 |

---

## 12. 后续阶段（不在 P0）

- **P1**：负信息素（卡死/碰撞格，+2 维，OBS_DIM=24）；成功轨迹优先回放或 BC 辅助损失。
- **P2**：停车位规则层（上方一行 5 个车位，P 控制停车）；GUI 演示；MAPPO/学习通信对比。
- **可选**：frame stacking（最近 4 帧）；recurrent（PPO-LSTM）。

---

## 13. 运行命令（实现后）

```bash
cd ".../nav_rl_project"
WEBOTS="/c/Program Files/Webots/msys64/mingw64/bin/webots.exe"

# 冒烟
NAV_MODE=smoke NAV_SMOKE_STEPS=100 "$WEBOTS" \
  --batch --mode=fast --no-rendering --stdout --stderr worlds/empty.wbt

# 训练
NAV_MODE=train NAV_MAX_TRAIN_STEPS=300000 NAV_RANDOM_STEPS=10000 \
  NAV_EVAL_EVERY=20000 NAV_EVAL_EPISODES=3 "$WEBOTS" \
  --batch --mode=fast --no-rendering --stdout --stderr worlds/empty.wbt

# 10 局评估
NAV_MODE=eval NAV_MODEL_PATH=models/p0/best.pt NAV_EVAL_EPISODES=10 "$WEBOTS" \
  --batch --mode=fast --no-rendering --stdout --stderr worlds/empty.wbt

# GUI
# 把 run_gui.bat 的 NAV_MODEL_PATH 改成 models/p0/best.pt 后双击
```

---

## 14. 实施顺序

1. 新增 `pheromone.py` + 单元测试；
2. `config.py` 增加常量、`OBS_DIM=22`；
3. `supervisor_manager.py` 接入信息素/时间/队友特征；
4. 冒烟：22 维观测、无 NaN、成功回填；
5. 短训练 1 局验证；
6. 正式 300k；
7. 10 局评估 + 曲线 + 对比；
8. 根据结果决定 P1。

---

## 15. 待确认

- 训练日志/模型是放 `logs/p0`、`models/p0`，还是直接覆盖默认 `logs`、`models/saved`？（建议单独目录，保留基线）
- P0 是否启用“425k 前 11 列权重热启动”？（建议先不启用）
- P1 的负信息素是否在 P0 训练完看结果后再加？（建议是）
