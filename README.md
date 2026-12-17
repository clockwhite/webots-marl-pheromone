# 多智能体聚集 + 避障（Webots R2025a）

5 台 e-puck 在 2×2 m 场地内避开 7 面墙，聚集到目标点 `(0, 0.9)`（world 里的 `WoodenBox`）。
算法主线是**参数共享 SAC**：一个 Actor/Critic 服务 5 个智能体，Supervisor 统一做观测、奖励和推理。

---

## 1. 目录结构

```
nav_rl_project/
├── worlds/empty.wbt                     # 我们的 R2025a 世界（由「其他资源」移植）
├── controllers/
│   ├── robot_controller/robot_controller.py      # e-puck 端：传感器上行 + 动作下行
│   └── supervisor_manager/
│       ├── supervisor_manager.py        # 环境 reset/step/观测/奖励 + 训练/评估入口
│       ├── config.py                    # 场景与超参数（支持环境变量覆盖）
│       ├── sac.py                       # 参数共享 SAC
│       ├── networks.py                  # Actor / Twin Critic
│       ├── replay_buffer.py             # 经验回放
│       ├── pheromone.py                 # P1：长程信息素扩散场（stigmergy）
│       └── utils.py
├── docs/P1_diffusion_field_plan.md      # P1 扩散场设计与记录
├── docs/P0_pheromone_plan.md            # P0 网格信息素（历史）
├── tools/plot_training.py               # 把 logs/p1/*.csv 画成训练曲线
├── logs/p1/                             # P1 train_log.csv / eval_log.csv / 曲线
├── models/p1/                           # P1 latest.pt / best.pt / final.pt
├── logs/p0/、models/p0/                 # P0 归档，用于对比
├── runs/500k_baseline/                  # 归档的 500k 基线（11 维观测）
├── run_gui.bat                          # 双击打开 3D 界面并加载 P1 best.pt
└── requirements.txt
```

## 2. 环境与移植说明

- Webots：**R2025a**（`C:\Program Files\Webots`）。
- Python：Webots 启动控制器时使用 PATH 里的 `python`。本机是 Anaconda `D:\anaconda\python.exe`（Python 3.11.10，torch 2.9.0，numpy 2.2.5）。
  如果 Webots 用了别的 Python，在 `Preferences → Python command` 里显式填 `D:\anaconda\python.exe`。
- 依赖：`pip install -r requirements.txt`（torch、numpy、matplotlib、pandas）。

移植步骤（已执行）：

1. 用 `其他资源/empty.wbt` 覆盖 `worlds/empty.wbt`。与参考仓的 R2022a 世界正文完全一致，只多了 R2025a 文件头和 6 条远程 `EXTERNPROTO`。
2. 把 `其他资源/cache_assets/` 的 15 个 SHA1 缓存文件复制到
   `%LOCALAPPDATA%\Cyberbotics\Webots\cache\assets\`（已有同名文件也已覆盖）。
   其中 6 个对应 world 里的 6 条 `EXTERNPROTO`，另外 9 个是传递依赖。
   加载日志中没有出现下载请求，缓存文件齐全时可离线使用。

## 3. 快速开始

所有命令在 `nav_rl_project/` 下执行。Webots 可执行文件：

```bash
WEBOTS="/c/Program Files/Webots/msys64/mingw64/bin/webots.exe"
```

### 3.1 冒烟测试（随机动作，确认世界/通道正常）

```bash
NAV_MODE=smoke NAV_SMOKE_STEPS=100 "$WEBOTS" \
  --batch --mode=fast --no-rendering --stdout --stderr worlds/empty.wbt
```

定向碰撞测试（robot0 撞墙、robot1 撞场地边界）：

```bash
NAV_MODE=smoke NAV_SMOKE_STEPS=100 NAV_SMOKE_ACTION=collide "$WEBOTS" \
  --batch --mode=fast --no-rendering --stdout --stderr worlds/empty.wbt
```

### 3.2 训练（无渲染、尽可能快）

```bash
NAV_MODE=train "$WEBOTS" \
  --batch --mode=fast --no-rendering --stdout --stderr worlds/empty.wbt
```

短训练自检（约 1 个 episode）：

```bash
NAV_MODE=train NAV_MAX_TRAIN_STEPS=500 NAV_RANDOM_STEPS=100 \
  NAV_EVAL_EVERY=500 NAV_EVAL_EPISODES=1 "$WEBOTS" \
  --batch --mode=fast --no-rendering --stdout --stderr worlds/empty.wbt
```

训练会写：

- `logs/p1/train_log.csv`：每局回报、到达比例、碰撞数、首次到达步数、卡死事件、SAC loss、alpha
- `logs/p1/eval_log.csv`：每 `EVAL_EVERY` 步的评估指标
- `models/p1/latest.pt`、`best.pt`、`final.pt`、`step_*.pt`

P1 默认跑 300k 步；`logs/p1`、`models/p1` 可以用 `NAV_LOG_DIR`、`NAV_MODEL_DIR` 覆盖。

**MAPPO（CTDE，可选算法对比）**：

```bash
NAV_MODE=train_mappo NAV_MAX_TRAIN_STEPS=300000 \
  NAV_LOG_DIR=logs/mappo NAV_MODEL_DIR=models/mappo "$WEBOTS" \
  --batch --mode=fast --no-rendering --stdout --stderr worlds/empty.wbt

NAV_MODE=eval NAV_MODEL_PATH=models/mappo/best.pt NAV_EVAL_EPISODES=10 "$WEBOTS" \
  --batch --mode=fast --no-rendering --stdout --stderr worlds/empty.wbt
```

MAPPO 用共享 actor（22 维局部观测）+ 集中 critic（5×22 联合观测、团队奖励均值）；`run_eval` 检测到非 SAC checkpoint 会自动只加载 actor。

> MAPPO 已完成 300k（202k 部分 + 98k resume）：3 局 eval 最好 0.293（280,832 步），独立 10 局 0%/28%/9.2/1000/0.112，多局 0 台到达；不稳定，不采用。日志/模型在 `logs/mappo_resume/`、`models/mappo_resume/`。最终仍是 P1.3 + 4上1下（0.339）；P4 `final.pt`（40%/76%/9.7/0.322）可作为替代。

> **P5 测地距离势场奖励**（`NAV_GEODESIC=1` 开启；默认 0 保持 P1.3 原行为，`distance_field.py`）：用目标点 Dijkstra 测地距离 `d_geo` 的势能差替代直线进度，并加离墙 <7cm 线性扣分。500k 训练后独立 10 局：`models/p5/best.pt` **30%/68%/8.2/907/0.291**；30 局配对诊断：P5 46.7%/81.3%/8.07/885.5/0.348，P1.3 40.0%/84.0%/10.90/879.8/0.360（P5 success 与碰撞更好，arrived/代理分略低）。详见 `docs/FINAL_RESULTS.md` 5.3 与 `docs/FAILURE_ANALYSIS.md`。

> **最终解法（2000 步上限，2026-12-17 确认）**：**`models/p4/final.pt` + P7 规则 + `NAV_GEODESIC=0` + 默认 `MAX_STEPS=2000`**。多种子 80 局（seed 0 30 局 + seed 1–5 各 10 局）**success 93.8%（95% CI 86.2–97.3%）/ arrived 96.8% / collisions 10.65 / steps 1036.8**；同协议参考仓 actor（无规则）为 55.0% / 87.5% / 46.02 / 1270.2。若关闭手写规则做纯策略对比，P4 单独网络只有 13.3% / 42.7% / 44.43（不如参考仓）；完整说明与复现命令见 `docs/RESULTS_2000.md`。`config.py` 的 `MAX_STEPS` 默认已改为 2000（`NAV_MAX_STEPS=1000` 可复现旧参考设置）。

### 3.3 评估 / 看效果

```bash
# 无渲染评估（最快，适合批量评估）
NAV_MODE=eval "$WEBOTS" --batch --mode=fast --no-rendering --stdout --stderr worlds/empty.wbt

# 带 3D 界面看 P1 策略：不要加 --batch / --no-rendering
NAV_MODE=eval NAV_MODEL_PATH=models/p1/best.pt "$WEBOTS" worlds/empty.wbt

# 想看归档的 500k 基线（11 维观测）
NAV_MODE=eval NAV_MODEL_PATH=runs/500k_baseline/step_425319.pt "$WEBOTS" worlds/empty.wbt
```

Windows 下也可以直接双击 `run_gui.bat`，它会打开 Webots 3D 视图并加载 `models/p1/best.pt`。

`eval` 默认读取 `models/p1/latest.pt`；用 `NAV_MODEL_PATH` 可以指定任意 checkpoint。没有模型时退化为随机初始化策略。
注意：P1 是 22 维网络，不能加载 500k 基线的 11 维 checkpoint；P0 虽然也是 22 维，但信息素特征语义不同（局部网格 vs 长程场），也不要混用。
`--no-rendering` 只是训练/批量评估时为了速度关掉画面，不影响控制器逻辑；想看画面就去掉它，或者用 GUI 打开 `worlds/empty.wbt`。

**看参考仓的 actor**（用它原本的二值化观测）：

```bash
NAV_MODE=eval_ref NAV_REFERENCE_OBS=1 NAV_REF_EPISODES=10 \
  NAV_RECOVERY=0 NAV_FINAL_APPROACH=0 NAV_PARK_SLOTS=0 \
  "$WEBOTS" --batch --mode=fast --no-rendering --stdout --stderr worlds/empty.wbt
```

去掉 `--batch --mode=fast --no-rendering` 就是带界面的 10 局演示。

### 3.4 画训练曲线

```bash
python tools/plot_training.py --log-dir logs/p1   # 输出 logs/p1/training_curves.png
```

## 4. 架构与消息协议

```
Supervisor（supervisor_manager.py）
  ├─ 读取 5 台机器人位姿（getFromDef / getPosition）
  ├─ 从 receiver_i 收 8 路 ps 原始值
  ├─ 更新长程信息素扩散场（时间/空间衰减 + 幅度下限 + 首次到达回填）
  ├─ 计算 22 维观测（11 基础 + 11 群体特征）、奖励、done
  ├─ 参数共享 SAC 一次前向出 5 组动作
  └─ emitter_i 下发 [v_left, v_right] ∈ [-1, 1]
        │  channel i
        ▼
e-puck（robot_controller.py）
  ├─ receiver 取最新一帧动作 → 左右轮速度 = action × 7.536 rad/s
  └─ emitter 回传 ps0..ps7 原始值（逗号分隔）
```

- 通道号 = 机器人编号。`robot_controller` 启动时显式 `setChannel(id)`，因此不依赖 world 里是否写了 `emitter_channel`（`e-puck1` 就省略了，默认值刚好是 1）。
- 碰撞用**几何判定**，不用 `getContactPoints()`：R2025a 的接触点会把机身与地面的接触也算进来（z≈0），噪声很大。现在直接把机器人中心与 7 面墙的矩形、场地内边界 ±1.0、其他机器人中心距做比较，半径 0.038 m、互撞阈值 0.080 m。

## 5. 观测 / 动作 / 奖励 / 终止

| 项 | 定义 |
|---|---|
| 观测（22 维） | 8 路 ps / 4095；`(goal_x-x)/0.97`、`(goal_y-y)/0.97`；朝向/π；时间 3 维；信息素 4 维；最近队友 3 维；到达比例 1 维 |
| 动作（2 维） | 左右轮归一化速度 ∈ [-1,1]，乘 7.536 rad/s |
| 奖励 | P1.3 简化版：`10×个体进度 + 0.6×到达 − 0.5×碰撞 − 0.01×时间`；团队/近墙/卡死/分散/成功 bonus 权重为 0（卡死仅用于日志和脱困触发） |
| 到达半径 | 0.18 m（几何依据见 docs/P0_pheromone_plan.md；扩散场见 docs/P1_diffusion_field_plan.md） |
| 成功 | 5 台全部在半径内并保持 3 步 |
| 超时 | 默认 2000 步（32 ms/步 ≈ 64 s；最终解法）；`NAV_MAX_STEPS=1000` 对应参考仓 32 s 设置 |
| 碰撞 | 几何间距的上升沿（墙矩形 / 场地边界 / 机器人互撞），每台机器人每局计一次事件 |

**P1 的 11 个额外维度**：

- 时间 3：`no_progress/100`、`(dist-best_dist)/0.5`、最近 50 步位移/0.1；
- 信息素 4：浓度上升方向（车身系单位向量 2 维）、局部浓度、是否存在成功轨迹；
- 最近队友 3：车身系相对位置 (dx, dy)、距离；
- 团队 1：已到达车数 / 5。

**P1 扩散场**：每个到达车的轨迹点是一个信息源，信息素在 **60×60 自由网格**上按测地距离传播，墙格不可通行：

```
A_j(t) = max(A0 * exp(-age/τ), A_min)
C(x)   = Σ_j A_j(t) / (1 + (d_geo(x,p_j) / L)^2)
```

`d_geo` 是绕墙的最短路径距离；`L=0.35 m`、`τ=600 步`、`A_min=0.02`。Cauchy 长尾让 1.5 m 外仍有信号，时间衰减 + 幅度下限保证不会完全消失；策略观测的是 `C(x)` 的**单位上升方向**，即“往信息素越来越强的方向走”。**墙会挡住信息素**：方向绕墙，不会指向墙内；墙边用单侧差分。任意一台车第一次进入 0.18 m 时，立刻回填它整条轨迹（stride=5）。完整设计见 `docs/P1_diffusion_field_plan.md`。

**P1.4 信息素引导脱困**：连续 100 步没有刷新 `best_dist`，且本局已有成功轨迹时，先倒车 20 步，再沿信息素 ascent 转向/前进最多 150 步；前方声呐 >1500 时原地转向。动作覆盖后存入回放池。`NAV_RECOVERY=0` 可关闭（参考仓对比时建议关闭）。

**P1.5 最后接近（P7 优化）**：距离 0.18–0.30 m 时按距离自适应速度朝目标推进（0.30 m 处约 0.55、0.18 m 处 0.25，`NAV_FINAL_APPROACH_ACTION` 可调），到 0.18 m 内交还策略；被挡时倒车 10 步→旋转 20 步循环，不再原地不动。`NAV_FINAL_APPROACH=0` 可关闭。

10 局评估（修复前，best.pt + 脱困 + 最后接近）：**success 30%、arrived 78%、collisions 26.0、steps 926、score 0.327**。

**P1.6 上方车位 A（默认启用，P7 两段式进位）**：4 个上方车位（`y=0.93`，`x=-0.15,-0.05,0.05,0.15`）+ 1 个下方车位（`(0, 0.75)`，最后一台专用）。前 4 台到达车先到车位正下方 `y=0.81`（仍在目标 0.18 m 圈内）对准，再垂直进位，避免横穿已停车排；第 5 台自动拿下方车位；被挡时倒车/旋转重试。`NAV_PARK_SLOTS=0` 可关闭。旧规则 10 局：30%/80%/14.0/905/0.339；**P7 规则 30 局配对：P1.3 53.3%/88.0%/10.47/851.4/0.382，P5 63.3%/87.3%/8.63/871.9/0.375**（详见 `docs/FAILURE_ANALYSIS.md` 第 6 节）。

`config.py` 里几乎所有参数都能用环境变量覆盖，例如：
`NAV_BINARIZE_SONAR=1`（复刻参考仓的 ±1 二值化）、`NAV_GEODESIC=0`（关闭测地势场奖励，回退直线距离）、`NAV_WALL_CLEARANCE_PENALTY`、`NAV_WALL4_MODE=normal|flat|remove`（右下角斜墙消融；`flat` 压平、`remove` 删除）、`NAV_EPISODE_SCRIPT`（配对消融用的固定墙位/出生点 JSONL）、`NAV_MAX_STEPS`（时间上限，**默认 2000**；`NAV_MAX_STEPS=1000` 复现参考仓设置；消融见 `docs/MAXSTEPS_ABLATION.md`）、`NAV_EVAL_EVERY`、`NAV_RANDOM_STEPS`、`NAV_MAX_TRAIN_STEPS`、`NAV_LOG_DIR`、`NAV_MODEL_DIR`。

## 6. 与参考仓的关键差异

参考仓 `nav_task-main/` 根目录是**不完整模板**（`supervisor_manager.py:215` 处一段未缩进中文会直接 `IndentationError`，且缺 `sac_rl.py` / `models` 源码）；完整 SAC 在
`juji-chanjing - dongtai/`。本项目的差异与修复：

| 问题 | 参考仓 | 本项目 |
|---|---|---|
| 世界版本 | R2022a，无 `EXTERNPROTO` | R2025a + 远程 proto + SHA1 缓存 |
| 复位方式 | `simulationReset()`，会把 e-puck 的 receiver 状态一起重置，机器人收不到动作 | 手动复位：设位姿 + `resetPhysics()`，控制器全程存活 |
| 传感器归一化 | 按 0..1023 归一化，但 E-puck 实际量程是 0..4095，大量读数被截断 | 按 4095 归一化 |
| 观测 | 8 路声呐二值化成 ±1；朝向直接塞 0..2π（与声明的 [-1,1] 不符） | 连续 [0,1]；朝向折到 [-1,1]；再叠加信息素/时间/队友/到达比例（22 维） |
| 群体信息 | 无 | 长程信息素扩散场（首次到达即回填轨迹）+ 时间特征 + 最近队友 + 到达比例 |
| 进度奖励 | `obs_history[steps-2]`，跨 episode 不清空 → 取到上一局观测 | 显式保存 `prev_dist` |
| 碰撞 | 不计，仅传感器惩罚 | 几何间距判定（墙矩形、场地边界、机器人互撞），上升沿计数 |
| 终止 | 只按 1000 步超时 | 全部到达提前结束 + 超时；成功终止才 bootstrap 关闭 |
| 训练循环 | `random_steps=0`、`evaluate_freq=1`（每步评估 3 局） | 10000 步随机预热、每 20000 步评估 3 局 |
| 依赖 | `gym`、`wandb`、DDPG 都是多余依赖 | 纯 torch + numpy，无 gym/wandb |
| 预训练权重 | `models/saved/sac_mid/*`（基于二值化观测训练） | 未复用；P1 是 22 维，从头训练，不能加载 11 维基线权重 |

## 7. 作业评分怎么对应

| 评分项 | 本项目指标 | 可继续优化的点 |
|---|---|---|
| 到达目标附近（40%） | `eval_log.csv` 的 `arrived_frac` / `success_rate` | 课程学习（先少墙后多墙）、到达奖励退火 |
| 少量或无碰撞（40%） | `collisions`（每局碰撞事件数） | 碰撞惩罚加大、加"近墙"惩罚、奖励里加入声呐惩罚 |
| 完成步数（20%） | `mean_steps`，成功即提前结束 | 每步时间惩罚、成功时按剩余步数给 bonus |

当前实现选择的是**每局随机墙位、局内墙静止**（与参考仓一致）。如果后续想改成"局内动态障碍"，在 `supervisor_manager.py` 的 `step()` 里每 N 步更新 `self.walls[i]` 的 `translation` 即可。

## 8. 常见问题

- **world 加载时卡在下载 proto**：确认 15 个缓存文件在
  `%LOCALAPPDATA%\Cyberbotics\Webots\cache\assets\`，文件名不能改。
- **GUI 里报 `ModuleNotFoundError: torch`**：Webots 用的是 PATH 里的 `python`；双击 `run_gui.bat` 时 Explorer 的 PATH 可能不含 Anaconda。`run_gui.bat` 已把 `D:\anaconda` 放到 PATH 最前并检查 torch。若仍失败，在 `Tools → Preferences → Python command` 里填 `D:\anaconda\python.exe`。
- **`e-puck_wifi.dll` / remote control 报错**：E-puck proto 的 `window` 默认值会触发 WiFi 远程控制插件，而 R2025a 安装里只有源码没有 DLL。world 里 5 台 E-puck 已设置 `window "<none>"` 关闭它；如果重新出现，检查这行是否被删掉。
- **训练太慢**：`--batch --mode=fast --no-rendering` 是必须的；GUI 实时模式只适合看效果。
- **想从头训练**：删除 `logs/p1/` 和 `models/p1/`；`config.py` 的 `MAX_TRAIN_STEPS` 默认 3e5（CPU 约 1–1.5 小时量级）。参考仓用的 3e6 可以 `NAV_MAX_TRAIN_STEPS=3000000` 覆盖，但会跑很久。
- **P1 与 500k 基线的 checkpoint 不通用**：P1 是 22 维输入，基线是 11 维；`runs/500k_baseline/` 只用于对比和 GUI 回看。P0 也是 22 维，但信息素特征语义不同，不能与 P1 混用。
