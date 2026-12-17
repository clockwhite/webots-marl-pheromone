"""任务场景与训练超参数。

所有路径都相对于 supervisor_manager 控制器目录（Webots 启动控制器时的工作目录），
因此直接用 python 运行时请先 cd 到本目录。
"""

import os

# ---------------------------------------------------------------- 场景
NUM_ROBOTS = 5
NUM_WALLS = 7
ROBOT_DEF_PREFIX = "e-puck"
WALL_DEF_PREFIX = "wall"

# 目标点：world 里的 WoodenBox 位于 (0.021, 0.890)，参考仓使用 (0, 0.9)
GOAL_X = 0.0
GOAL_Y = 0.9
POSITION_NORM = 0.97  # 参考仓把 ±0.97 m 映射到 ±1

# ---------------------------------------------------------------- 观测 / 动作
SONAR_MAX = 4095.0  # E-puckDistanceSensor.lookupTable 的最大输出
SONAR_COUNT = 8
# P0：原 11 维 + 时间 3 + 信息素 4 + 最近队友 3 + 到达比例 1
OBS_DIM = 22
REF_OBS_DIM = 11  # 参考仓 actor 的观测维度（不要混用）
ACTION_DIM = 2
MAX_WHEEL_VELOCITY = 7.536  # rad/s

# 观测是否二值化。参考仓默认二值化（±1），会丢失距离信息；
# 这里默认保留连续值 [0, 1]，更符合“基于距离传感器参数作为观测”。
BINARIZE_SONAR = os.environ.get("NAV_BINARIZE_SONAR", "0") == "1"
SONAR_BIN_THRESHOLD = 0.6  # 仅在 BINARIZE_SONAR 时生效，对应归一化后的阈值

# 完全复刻参考仓的观测：0..1023 归一化 + 0.6 阈值二值化 + 朝向 0..2π
REFERENCE_OBS = os.environ.get("NAV_REFERENCE_OBS", "0") == "1"

# ---------------------------------------------------------------- Episode
MAX_STEPS = int(os.environ.get("NAV_MAX_STEPS", "2000"))  # 32 ms/步：2000≈64 s（最终解法）；1000≈32 s（参考仓设置）
# 几何依据：e-puck 机身半径 0.037 m，5 台的紧致排布最小容器半径约 0.10 m；
# 目标距边界只有 0.1 m，0.18 m 截断后仍有约 0.08 m² 可用面积，足够 5 台腾挪。
ARRIVE_RADIUS = 0.18  # m
HOLD_STEPS_FOR_SUCCESS = 3  # 全部进入半径并保持 3 步（≈0.1 s）
RESET_WARMUP_STEPS = 5  # reset 后忽略这几步的接触，避免出生位置重叠被误判为碰撞

# 几何碰撞判定：机身半径 + 墙半尺寸 + 场地内边界
ROBOT_RADIUS = 0.038  # e-puck 机身半径约 0.037 m
ROBOT_ROBOT_COLLISION_DIST = 0.080  # 两机身半径之和略留余量
ARENA_INNER_HALF = 1.0  # RectangleArena 2×2，边界墙内表面在 ±1.0
WALL_HALF_X = 0.2  # Wall size 0.4 0.01 0.3
WALL_HALF_Y = 0.005
# 消融：右下角斜墙 wall4（原 world 中 rotation 30°）
# normal=原始斜墙；flat=压平为水平（yaw=0，仍保留在右下）；remove=移到场地外
WALL4_MODE = os.environ.get("NAV_WALL4_MODE", "normal").strip().lower()

# ---------------------------------------------------------------- 奖励
# P1.3：回到 500k 基线的最简奖励，避免“站着不动”成为局部最优。
# 团队/最差/分散/近墙/卡死/成功 bonus 的权重置 0，代码保留便于以后做 ablation。
REWARD_PROGRESS_SCALE = 10.0
REWARD_COLLISION_PENALTY = 0.5
REWARD_ARRIVAL_BONUS = 0.5
REWARD_STAY_BONUS = 0.1
REWARD_TIME_PENALTY = 0.01
REWARD_SONAR_PENALTY = 0.0
REWARD_TEAM_PROGRESS_SCALE = 0.0
REWARD_TEAM_SPREAD_PENALTY = 0.0
REWARD_SUCCESS_BONUS = 0.0
REWARD_TEAM_WORST_SCALE = 3.0  # 最远那台车的距离进度，5 台共享：把注意力放到掉队的车上

# P5：测地距离势场奖励（墙感知最短路）
# 用 Dijkstra 从目标点算出的绕墙最短距离 d_geo 替换直线距离；
# 进度奖励 = (d_geo_prev - d_geo_curr) * SCALE（势能差，来回抵消，不刷分），
# 最远车团队奖励与时间特征（no_progress/regret）也使用 d_geo。
REWARD_GEODESIC = os.environ.get("NAV_GEODESIC", "0") == "1"
GEODESIC_GRID_SIZE = 60
GEODESIC_HALF_EXTENT = 1.0
# 靠近墙的负奖励：机器人中心到最近墙面的净距 < MARGIN 时线性扣分
REWARD_WALL_CLEARANCE_PENALTY = float(
    os.environ.get("NAV_WALL_CLEARANCE_PENALTY", "0.05")
)
WALL_CLEARANCE_MARGIN = 0.07  # m

# 到达后停车：连续 PARK_STEPS 步在 PARK_RADIUS 内就把动作置零，避免在目标点互挤
PARK_ON_ARRIVAL = os.environ.get("NAV_PARK_ON_ARRIVAL", "0") == "1"
PARK_STEPS = 3
PARK_RADIUS = ARRIVE_RADIUS

# 卡死检测：窗口内位移过小就判为卡死
STUCK_WINDOW = 10
STUCK_DISTANCE = 0.01  # m
REWARD_STUCK_PENALTY = 0.0  # 只保留卡死检测用于日志/观测，不进入奖励

# ---------------------------------------------------------------- P1.4 信息素引导脱困
# 连续 RECOVERY_TRIGGER_STEPS 步没有刷新 best_dist，且本局已有成功轨迹时：
# 先倒车，再朝信息素浓度上升方向转向/前进；只覆盖动作，不改变策略网络。
RECOVERY_ENABLED = os.environ.get("NAV_RECOVERY", "1") == "1"
RECOVERY_TRIGGER_STEPS = 100
RECOVERY_REVERSE_STEPS = 20
RECOVERY_FORWARD_STEPS = 150
RECOVERY_FORWARD_ACTION = 0.7
RECOVERY_TURN_GAIN = 1.5
RECOVERY_FRONT_SONAR_THRESHOLD = 300.0  # raw≈2.5 cm（旧值 1500≈1 cm，太晚）

# P1.5 最后接近：距离 0.18–0.30 m 时朝目标对准并推进
# P7：按剩余距离自适应速度（0.30 m 处约 0.55，0.18 m 处 0.25），并加入被挡后倒车/旋转脱困
FINAL_APPROACH_ENABLED = os.environ.get("NAV_FINAL_APPROACH", "1") == "1"
FINAL_APPROACH_RADIUS = 0.30
FINAL_APPROACH_ACTION = float(os.environ.get("NAV_FINAL_APPROACH_ACTION", "0.55"))
FINAL_APPROACH_NEAR_ACTION = float(
    os.environ.get("NAV_FINAL_APPROACH_NEAR_ACTION", "0.25")
)
FINAL_APPROACH_TURN_GAIN = 2.0
FINAL_APPROACH_FRONT_SONAR = 250.0  # raw≈2.8 cm（旧值 1000≈1.3 cm，太晚）
# 被挡时：先倒车 REVERSE_STEPS 步，再原地旋转到 CYCLE 结束，循环
FINAL_APPROACH_BLOCKED_CYCLE = 30
FINAL_APPROACH_REVERSE_STEPS = 10
FINAL_APPROACH_REVERSE_ACTION = 0.5
FINAL_APPROACH_SPIN_ACTION = 0.6

# P1.6 上方车位 A：已到达车开到目标上方一行 5 个车位再停，避免堵住下方进场路线
PARK_SLOTS_ENABLED = os.environ.get("NAV_PARK_SLOTS", "1") == "1"
# 4 个上方车位 + 1 个下方车位(0,0.75)：前 4 台到达车停上方，最后一台
# 自动拿到下方车位，从下方进场，不再被 4 台已停车堵住。
PARK_SLOTS = (
    (-0.15, 0.93),
    (-0.05, 0.93),
    (0.05, 0.93),
    (0.15, 0.93),
    (0.0, 0.75),
)
PARK_SLOT_UPPER_COUNT = 4
PARK_SLOT_TOLERANCE = 0.015
PARK_SLOT_FORWARD_GAIN = 4.0
PARK_SLOT_MAX_FORWARD = 0.35
PARK_SLOT_TURN_GAIN = 2.0
PARK_SLOT_FRONT_SONAR = 400.0  # raw≈1.9 cm（旧值 2000≈0.6 cm，等于贴脸）
# P7：上方车位先从车位正下方 y=0.81（仍在目标 0.18 m 圈内）对准再垂直进位，
# 避免从侧面横穿已停车排被卡住；被挡时倒车+旋转重试
PARK_SLOT_STAGING_Y = 0.81
PARK_SLOT_STAGE_TOLERANCE = 0.02
PARK_SLOT_STAGE_X_TOLERANCE = 0.05
PARK_SLOT_BLOCKED_CYCLE = 30
PARK_SLOT_REVERSE_STEPS = 10
PARK_SLOT_REVERSE_ACTION = 0.4
PARK_SLOT_SPIN_ACTION = 0.6

# ---------------------------------------------------------------- 信息素扩散场（P1）
# 每个轨迹点贡献 A_j(t) / (1 + (d/L)^2)；
# A_j(t) = max(A0 * exp(-age/tau), A_min)：空间长尾 + 时间衰减 + 幅度下限。
# 因此远处的车也能看到一个明确的“浓度上升方向”，信号不会完全消失。
PHEROMONE_GRID_SIZE = 60  # 60×60 测地网格，墙格不可通行
PHEROMONE_HALF_EXTENT = 1.0
PHEROMONE_REFRESH_EVERY = 20  # 每 20 步重算一次测地场
PHEROMONE_LENGTH_SCALE = 0.35  # 空间长尾尺度 L（m）
PHEROMONE_TIME_CONSTANT = 600.0  # 时间衰减常数 tau（步）
PHEROMONE_MIN_AMPLITUDE = 0.02  # 幅度下限，保证不归零
# 轨迹回填用“起点弱、终点强”的幅度斜坡：让浓度沿轨迹指向目标，而不是指向最近点
PHEROMONE_ARRIVAL_AMPLITUDE_START = 0.2
PHEROMONE_ARRIVAL_AMPLITUDE_END = 1.0
PHEROMONE_GOAL_AMPLITUDE = 5.0
PHEROMONE_PATH_STRIDE = 5  # 轨迹每 5 步取一个信息源
PHEROMONE_CONC_NORM = 1.0
PHEROMONE_MAX_SOURCES = 2000

# ---------------------------------------------------------------- 时间 / 队友特征
NO_PROGRESS_NORM = 100.0
NO_PROGRESS_BEST_EPS = 0.01  # 距离改善超过这个值才算“有进展”
REGRET_NORM = 0.5
DISPLACEMENT_WINDOW = 50
DISPLACEMENT_NORM = 0.1
MATE_DIST_NORM = 0.5

# ---------------------------------------------------------------- 训练
SEED = int(os.environ.get("NAV_SEED", "0"))
REPLAY_SIZE = 300_000
BATCH_SIZE = 256
MIN_LEARN_SIZE = 64
GAMMA = 0.99
TAU = 0.005
LR = float(os.environ.get("NAV_LR", "3e-4"))
# 增训/resume：指定初始 checkpoint 与初始步数（0 表示从头）
INIT_MODEL = os.environ.get("NAV_INIT_MODEL", "").strip()
INIT_STEPS = int(os.environ.get("NAV_INIT_STEPS", "0"))
HIDDEN = 256

RANDOM_STEPS = int(os.environ.get("NAV_RANDOM_STEPS", "25000"))
EVAL_EVERY = int(os.environ.get("NAV_EVAL_EVERY", "20000"))
EVAL_EPISODES = int(os.environ.get("NAV_EVAL_EPISODES", "3"))
SAVE_EVERY = int(os.environ.get("NAV_SAVE_EVERY", "20000"))
# P1.3 与 500k 基线对齐
MAX_TRAIN_STEPS = int(os.environ.get("NAV_MAX_TRAIN_STEPS", "500000"))
LEARN_EVERY = int(os.environ.get("NAV_LEARN_EVERY", "1"))
# SAC 温度下限：防止 alpha 塌到 0.001–0.004 后完全停止探索
ALPHA_MIN = float(os.environ.get("NAV_ALPHA_MIN", "0.01"))

# ---------------------------------------------------------------- MAPPO（CTDE）
# 共享 actor（22 维局部观测）+ 集中 critic（5×22=110 维联合观测，团队奖励）
MAPPO_ROLLOUT_STEPS = int(os.environ.get("NAV_MAPPO_ROLLOUT", "256"))
MAPPO_EPOCHS = int(os.environ.get("NAV_MAPPO_EPOCHS", "10"))
MAPPO_MINIBATCH = 256
MAPPO_CLIP = 0.2
MAPPO_GAMMA = 0.99
MAPPO_LAMBDA = 0.95
MAPPO_LR = float(os.environ.get("NAV_MAPPO_LR", "3e-4"))
MAPPO_ENTROPY = 0.01
MAPPO_VALUE_COEF = 0.5
MAPPO_HIDDEN = 256
MAPPO_GLOBAL_DIM = NUM_ROBOTS * OBS_DIM

# 控制器的工作目录是 controllers/supervisor_manager，向上三级才是项目根目录
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _resolve(path):
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


# P1 单独放目录；P0 归档在 logs/p0、models/p0，500k 基线归档在 runs/500k_baseline
LOG_DIR = _resolve(os.environ.get("NAV_LOG_DIR", os.path.join("logs", "p1")))
MODEL_DIR = _resolve(os.environ.get("NAV_MODEL_DIR", os.path.join("models", "p1")))
