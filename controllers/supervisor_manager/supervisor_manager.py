"""多智能体聚集 + 避障任务的 Supervisor 环境与训练入口。

架构（与参考仓一致）：
    Supervisor 负责环境、观测、奖励和策略推理；
    5 台 e-puck 的 robot_controller 只做“传感器上行 / 动作下行”的透传。

运行方式（必须由 Webots 启动）：
    # 1. 冒烟测试：随机动作
    NAV_MODE=smoke NAV_SMOKE_STEPS=100 webots --batch --mode=fast --no-rendering worlds/empty.wbt

    # 2. 短训练自检
    NAV_MODE=train NAV_MAX_TRAIN_STEPS=500 NAV_RANDOM_STEPS=100 NAV_EVAL_EVERY=250 \
        webots --batch --mode=fast --no-rendering worlds/empty.wbt

    # 3. 正式训练
    NAV_MODE=train webots --batch --mode=fast --no-rendering worlds/empty.wbt

    # 4. 评估（读取 models/saved/latest.pt）
    NAV_MODE=eval webots --batch --mode=fast --no-rendering worlds/empty.wbt
"""

import csv
import json
import os
import sys
import time
import traceback
from collections import deque

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from controller import Supervisor

import config as C
from distance_field import GoalDistanceField
from mappo import MAPPO
from pheromone import PheromoneField
from replay_buffer import ReplayBuffer
from sac import SAC
from utils import ensure_dir, wrap_to_pi


class EpuckEnv:
    """把 Webots 世界包装成 5 智能体、共享策略的 Gym 风格环境。"""

    def __init__(self):
        self.supervisor = Supervisor()
        self.timestep = int(self.supervisor.getBasicTimeStep())
        self.rng = np.random.default_rng(C.SEED)

        self.episode = 0
        self.steps = 0
        self.hold = 0
        self.episode_collisions = 0
        self.in_contact = np.zeros(C.NUM_ROBOTS, dtype=bool)
        self.parked = np.zeros(C.NUM_ROBOTS, dtype=bool)
        self.arrival_hold = np.zeros(C.NUM_ROBOTS, dtype=np.int32)
        self.stuck_flags = np.zeros(C.NUM_ROBOTS, dtype=np.float32)
        self.position_history = deque(maxlen=C.STUCK_WINDOW)
        self.prev_dist = np.zeros(C.NUM_ROBOTS, dtype=np.float32)
        self.prev_geo = np.zeros(C.NUM_ROBOTS, dtype=np.float64)
        self.geo_distances = np.zeros(C.NUM_ROBOTS, dtype=np.float64)
        self.wall_geometry = []
        self.wall_clearances = np.full(C.NUM_ROBOTS, np.inf, dtype=np.float64)
        self.sonar = np.zeros((C.NUM_ROBOTS, C.SONAR_COUNT), dtype=np.float32)
        self.last_collision_flags = np.zeros(C.NUM_ROBOTS, dtype=np.float32)
        self.closed = False

        # P0：信息素与时间/队友特征
        self.obs_dim = C.REF_OBS_DIM if C.REFERENCE_OBS else C.OBS_DIM
        self.pheromone = PheromoneField(
            size=C.PHEROMONE_GRID_SIZE,
            half_extent=C.PHEROMONE_HALF_EXTENT,
            length_scale=C.PHEROMONE_LENGTH_SCALE,
            time_constant=C.PHEROMONE_TIME_CONSTANT,
            min_amplitude=C.PHEROMONE_MIN_AMPLITUDE,
            max_sources=C.PHEROMONE_MAX_SOURCES,
            robot_radius=C.ROBOT_RADIUS,
            refresh_every=C.PHEROMONE_REFRESH_EVERY,
        )
        # P5：墙感知测地距离场（从目标点 Dijkstra），所有车共享
        self.goal_field = GoalDistanceField(
            size=C.GEODESIC_GRID_SIZE,
            half_extent=C.GEODESIC_HALF_EXTENT,
            robot_radius=C.ROBOT_RADIUS,
        )
        self.trajectories = [[] for _ in range(C.NUM_ROBOTS)]
        self.best_dist = np.full(C.NUM_ROBOTS, np.inf, dtype=np.float64)
        self.no_progress = np.zeros(C.NUM_ROBOTS, dtype=np.int32)
        self.pos_history_50 = deque(maxlen=C.DISPLACEMENT_WINDOW)
        self.success_trail_exists = False
        self.first_success_step = -1
        self.stuck_events = 0
        self.stuck_prev = np.zeros(C.NUM_ROBOTS, dtype=bool)
        self.arrived_once = np.zeros(C.NUM_ROBOTS, dtype=bool)
        # 诊断/统计用（不影响策略）
        self.arrival_steps = np.full(C.NUM_ROBOTS, -1, dtype=np.int32)
        self.min_dist = np.full(C.NUM_ROBOTS, np.inf, dtype=np.float64)
        self.recovery_counts = np.zeros(C.NUM_ROBOTS, dtype=np.int32)
        self.stuck_counts = np.zeros(C.NUM_ROBOTS, dtype=np.int32)
        self.collision_counts = np.zeros(C.NUM_ROBOTS, dtype=np.int32)
        self.spawn_positions = np.zeros((C.NUM_ROBOTS, 2), dtype=np.float64)

        # P1.4 信息素引导脱困状态机
        self.recovery_phase = np.zeros(C.NUM_ROBOTS, dtype=np.int32)
        self.recovery_timer = np.zeros(C.NUM_ROBOTS, dtype=np.int32)
        self.recovery_events = 0

        # P1.6 上方车位
        self.slot_assignments = np.full(C.NUM_ROBOTS, -1, dtype=np.int32)
        self.slot_occupied = np.zeros(len(C.PARK_SLOTS), dtype=bool)
        # P7：车位两段式进位 + 被挡重试状态
        self.slot_staged = np.zeros(C.NUM_ROBOTS, dtype=bool)
        self.slot_blocked = np.zeros(C.NUM_ROBOTS, dtype=np.int32)
        self.final_blocked = np.zeros(C.NUM_ROBOTS, dtype=np.int32)

        self._refresh_nodes()
        self.initial_wall_rotations = [
            wall.getField("rotation").getSFRotation() for wall in self.walls
        ]
        # 配对消融：从 JSONL 读取每局的墙位/出生点（避免不同墙型导致出生采样 RNG 分叉）
        self.script_episodes = []
        script_path = os.environ.get("NAV_EPISODE_SCRIPT", "").strip()
        if script_path:
            if not os.path.isabs(script_path):
                script_path = os.path.join(C.PROJECT_ROOT, script_path)
            with open(script_path, "r", encoding="utf-8") as f:
                self.script_episodes = [
                    json.loads(line) for line in f if line.strip()
                ]
            print(
                f"[env] episode_script={script_path} episodes={len(self.script_episodes)}",
                flush=True,
            )
        self._init_comm()
        self._flush_receivers()

    # ------------------------------------------------------------------ 节点 / 通信
    def _refresh_nodes(self):
        self.robots = [
            self.supervisor.getFromDef(f"{C.ROBOT_DEF_PREFIX}{i}") for i in range(C.NUM_ROBOTS)
        ]
        self.walls = [
            self.supervisor.getFromDef(f"{C.WALL_DEF_PREFIX}{i}") for i in range(C.NUM_WALLS)
        ]
        missing = [f"e-puck{i}" for i, n in enumerate(self.robots) if n is None]
        missing += [f"wall{i}" for i, n in enumerate(self.walls) if n is None]
        if missing:
            raise RuntimeError(f"world 中找不到这些 DEF 节点: {missing}")

    def _init_comm(self):
        self.comm = []
        for i in range(C.NUM_ROBOTS):
            emitter = self.supervisor.getDevice(f"emitter{i}")
            receiver = self.supervisor.getDevice(f"receiver{i}")
            emitter.setChannel(i)
            receiver.setChannel(i)
            receiver.enable(self.timestep)
            self.comm.append({"emitter": emitter, "receiver": receiver})

    def _flush_receivers(self):
        for com in self.comm:
            receiver = com["receiver"]
            while receiver.getQueueLength() > 0:
                receiver.nextPacket()

    def close(self, status=0):
        if not self.closed:
            self.closed = True
            self.supervisor.simulationQuit(status)

    # ------------------------------------------------------------------ reset
    def reset(self):
        self.episode += 1
        self.steps = 0
        self.hold = 0
        self.episode_collisions = 0
        self.in_contact[:] = False
        self.last_collision_flags[:] = 0.0
        self.parked[:] = False
        self.arrival_hold[:] = 0
        self.stuck_flags[:] = 0.0
        self.position_history.clear()

        # P1 状态（信息素在墙随机化之后 reset，因为自由格子依赖墙的位置）
        self.trajectories = [[] for _ in range(C.NUM_ROBOTS)]
        self.best_dist[:] = np.inf
        self.no_progress[:] = 0
        self.pos_history_50.clear()
        self.success_trail_exists = False
        self.first_success_step = -1
        self.stuck_events = 0
        self.stuck_prev[:] = False
        self.arrived_once[:] = False
        self.arrival_steps[:] = -1
        self.min_dist[:] = np.inf
        self.recovery_counts[:] = 0
        self.stuck_counts[:] = 0
        self.collision_counts[:] = 0
        self.recovery_phase[:] = 0
        self.recovery_timer[:] = 0
        self.recovery_events = 0
        self.slot_assignments[:] = -1
        self.slot_occupied[:] = False
        self.slot_staged[:] = False
        self.slot_blocked[:] = 0
        self.final_blocked[:] = 0

        # 手动重置，不用 simulationReset：后者会把 e-puck 控制器的
        # receiver 状态一起重置，导致后续动作发不到机器人。
        script_record = None
        if self.script_episodes:
            script_record = self.script_episodes[
                (self.episode - 1) % len(self.script_episodes)
            ]
            self._apply_script_episode(script_record)
        else:
            self._randomize_walls()
        wall_geometry = self._wall_geometry()
        self.wall_geometry = wall_geometry
        self.pheromone.reset(wall_geometry)
        self.goal_field.reset(wall_geometry, (C.GOAL_X, C.GOAL_Y))
        if script_record is not None:
            positions = np.asarray(script_record["spawn"], dtype=np.float32)
        else:
            positions = self._sample_spawn_positions(wall_geometry)
        for i, robot in enumerate(self.robots):
            robot.getField("translation").setSFVec3f(
                [float(positions[i, 0]), float(positions[i, 1]), 0.0]
            )
            robot.getField("rotation").setSFRotation([0.0, 0.0, 1.0, 0.0])
            try:
                robot.resetPhysics()
            except Exception:
                robot.setVelocity([0.0] * 6)

        # 清掉上一局残留的传感器包和旧声呐，再 step 让机器人发本局第一帧；
        # 不能 step 之后再 flush，否则会把新包丢掉、首帧观测沿用上一局旧值。
        self.sonar.fill(0.0)
        self._flush_receivers()
        if self.supervisor.step(self.timestep) == -1:
            raise SystemExit

        positions_now = np.asarray(
            [robot.getPosition()[:2] for robot in self.robots], dtype=np.float64
        )
        self.spawn_positions = positions_now.copy()
        self.min_dist = np.linalg.norm(
            positions_now - np.array([C.GOAL_X, C.GOAL_Y]), axis=1
        )
        self.geo_distances = self._geodesic_distances(positions_now)
        self.best_dist = self.geo_distances.astype(np.float64).copy()
        self.wall_clearances = np.array(
            [self._wall_clearance(p, wall_geometry) for p in positions_now],
            dtype=np.float64,
        )
        obs = self._read_obs()
        self.prev_dist = self._distances(obs)
        self.prev_geo = self.geo_distances.copy()
        self.no_progress[:] = 0

        self.pos_history_50.clear()
        self.pos_history_50.append(positions_now.copy())
        for i in range(C.NUM_ROBOTS):
            self.trajectories[i].append(positions_now[i].copy())
        return obs

    def _randomize_walls(self):
        """每局随机墙位（参考仓做法，局内墙保持静止），返回墙的 (x, y)。"""
        layouts = [
            ([0.58, 0.68, 0.48], -0.20),
            ([0.57, 0.67, 0.48], 0.49),
            ([0.58, 0.68, 0.48], 0.157),
            ([-0.58, -0.68, -0.48], 0.05),
            ([0.255, 0.355, 0.455], -0.69),
            ([-0.59, -0.69, -0.48], 0.507),
            ([0.02, 0.12, 0.22], 0.25),
        ]
        wall_xy = []
        for wall, (xs, y) in zip(self.walls, layouts):
            x = float(self.rng.choice(xs))
            wall.getField("translation").setSFVec3f([x, float(y), 0.0])
            wall_xy.append((x, float(y)))
        # 消融实验只针对右下角 wall4（原 world 中的斜墙）；normal 不做额外修改
        if C.WALL4_MODE == "flat":
            self.walls[4].getField("rotation").setSFRotation([0.0, 0.0, 1.0, 0.0])
        elif C.WALL4_MODE == "remove":
            self.walls[4].getField("translation").setSFVec3f([5.0, 5.0, 0.0])
            wall_xy[4] = (5.0, 5.0)
        return np.asarray(wall_xy, dtype=np.float32)

    def _apply_script_episode(self, record):
        """按 script 的 walls/spawn 摆放，并叠加 WALL4_MODE 消融。"""
        for wall, w, rot in zip(
            self.walls, record["walls"], self.initial_wall_rotations
        ):
            wall.getField("translation").setSFVec3f(
                [float(w[0]), float(w[1]), 0.0]
            )
            wall.getField("rotation").setSFRotation([float(v) for v in rot])
        if C.WALL4_MODE == "flat":
            self.walls[4].getField("rotation").setSFRotation([0.0, 0.0, 1.0, 0.0])
        elif C.WALL4_MODE == "remove":
            self.walls[4].getField("translation").setSFVec3f([5.0, 5.0, 0.0])

    def _wall_geometry(self):
        """Return [(x, y, yaw, half_x, half_y)] for the 7 walls."""
        geometry = []
        for wall in self.walls:
            position = wall.getField("translation").getSFVec3f()
            rotation = wall.getField("rotation").getSFRotation()
            yaw = rotation[3] if rotation[2] >= 0 else -rotation[3]
            geometry.append(
                (position[0], position[1], yaw, C.WALL_HALF_X, C.WALL_HALF_Y)
            )
        return geometry

    @staticmethod
    def _wall_clearance(point, wall_geometry):
        """Distance from a 2D point to the nearest wall rectangle (0 if inside)."""
        best = float("inf")
        for wx, wy, yaw, half_x, half_y in wall_geometry:
            c, s = np.cos(yaw), np.sin(yaw)
            rel_x = float(point[0]) - wx
            rel_y = float(point[1]) - wy
            local_x = c * rel_x + s * rel_y
            local_y = -s * rel_x + c * rel_y
            dx = max(abs(local_x) - half_x, 0.0)
            dy = max(abs(local_y) - half_y, 0.0)
            distance = float(np.hypot(dx, dy))
            if distance < best:
                best = distance
        return best

    def _sample_spawn_positions(self, wall_geometry):
        """在 ±0.8 m 内撒点，按墙矩形 + 机器人半径 + 余量避开墙，并避开彼此。"""
        positions = []
        min_wall_clearance = C.ROBOT_RADIUS + 0.015
        min_robot_spacing = 0.10
        for _ in range(C.NUM_ROBOTS):
            best_candidate = None
            best_score = -float("inf")
            for _ in range(300):
                candidate = self.rng.uniform(-0.8, 0.8, size=2)
                clearance = self._wall_clearance(candidate, wall_geometry)
                if positions:
                    spacing = float(
                        np.min(
                            np.linalg.norm(
                                np.asarray(positions) - candidate, axis=1
                            )
                        )
                    )
                else:
                    spacing = float("inf")
                if clearance >= min_wall_clearance and spacing >= min_robot_spacing:
                    positions.append(candidate)
                    break
                score = min(
                    clearance - min_wall_clearance,
                    spacing - min_robot_spacing,
                )
                if score > best_score:
                    best_score = score
                    best_candidate = candidate
            else:
                if best_candidate is not None:
                    positions.append(best_candidate)
                else:
                    positions.append(self.rng.uniform(-0.8, 0.8, size=2))
        return np.asarray(positions, dtype=np.float32)

    def _apply_recovery(self, actions):
        """P1.4：连续无进展且已有成功轨迹时，沿信息素上升方向脱困。

        阶段 1：倒车 RECOVERY_REVERSE_STEPS 步；
        阶段 2：朝车身系 ascent 方向转向并前进，最多 RECOVERY_FORWARD_STEPS 步。
        只覆盖动作，不改变策略网络；覆盖后的动作会存入回放池。
        """
        if not C.RECOVERY_ENABLED or not self.success_trail_exists:
            return

        goal = np.array([C.GOAL_X, C.GOAL_Y], dtype=np.float64)
        for i, robot in enumerate(self.robots):
            if self.parked[i]:
                continue
            if C.PARK_SLOTS_ENABLED and self.slot_assignments[i] >= 0:
                self.recovery_phase[i] = 0
                continue

            position = robot.getPosition()
            distance = float(np.linalg.norm(np.asarray(position[:2]) - goal))
            if distance < C.ARRIVE_RADIUS:
                self.recovery_phase[i] = 0
                continue

            if self.recovery_phase[i] == 0:
                if self.no_progress[i] >= C.RECOVERY_TRIGGER_STEPS:
                    self.recovery_phase[i] = 1
                    self.recovery_timer[i] = C.RECOVERY_REVERSE_STEPS
                    self.no_progress[i] = 0
                    self.recovery_events += 1
                    self.recovery_counts[i] += 1
                else:
                    continue

            if self.recovery_phase[i] == 1:
                actions[i] = [-0.5, -0.5]
                self.recovery_timer[i] -= 1
                if self.recovery_timer[i] <= 0:
                    self.recovery_phase[i] = 2
                    self.recovery_timer[i] = C.RECOVERY_FORWARD_STEPS
                continue

            concentration, ascent_x, ascent_y = self.pheromone.field_and_gradient(
                position[0], position[1]
            )
            if concentration <= 1e-6:
                self.recovery_phase[i] = 0
                continue

            yaw = self._heading(robot) * np.pi
            cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
            body_x = cos_yaw * ascent_x + sin_yaw * ascent_y
            body_y = -sin_yaw * ascent_x + cos_yaw * ascent_y
            theta = np.arctan2(body_y, body_x)
            turn = float(np.clip(C.RECOVERY_TURN_GAIN * theta, -1.0, 1.0))

            front = max(self.sonar[i][0], self.sonar[i][7])
            if front > C.RECOVERY_FRONT_SONAR_THRESHOLD:
                if abs(turn) < 0.1:
                    turn = 0.6
                actions[i] = [float(np.clip(-turn, -1.0, 1.0)), float(np.clip(turn, -1.0, 1.0))]
            else:
                actions[i] = [
                    float(np.clip(C.RECOVERY_FORWARD_ACTION - turn, -1.0, 1.0)),
                    float(np.clip(C.RECOVERY_FORWARD_ACTION + turn, -1.0, 1.0)),
                ]

            self.recovery_timer[i] -= 1
            if self.recovery_timer[i] <= 0:
                self.recovery_phase[i] = 0

    def _apply_final_approach(self, actions):
        """P1.5：离目标 0.18–0.30 m 时，低速对准目标并推进，收掉最后的几厘米。"""
        if not C.FINAL_APPROACH_ENABLED:
            return

        goal = np.array([C.GOAL_X, C.GOAL_Y], dtype=np.float64)
        for i, robot in enumerate(self.robots):
            if self.parked[i] or self.recovery_phase[i] == 1:
                continue
            if C.PARK_SLOTS_ENABLED and self.slot_assignments[i] >= 0:
                continue

            position = robot.getPosition()
            delta = goal - np.asarray(position[:2], dtype=np.float64)
            distance = float(np.linalg.norm(delta))
            if distance <= C.ARRIVE_RADIUS or distance > C.FINAL_APPROACH_RADIUS:
                self.final_blocked[i] = 0
                continue

            yaw = self._heading(robot) * np.pi
            cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
            body_x = cos_yaw * delta[0] + sin_yaw * delta[1]
            body_y = -sin_yaw * delta[0] + cos_yaw * delta[1]
            theta = float(np.arctan2(body_y, body_x))
            turn = float(
                np.clip(C.FINAL_APPROACH_TURN_GAIN * theta, -1.0, 1.0)
            )

            # 距离越远走得越快：0.30 m 处 FINAL_APPROACH_ACTION，0.18 m 处 NEAR_ACTION
            frac = float(
                np.clip(
                    (distance - C.ARRIVE_RADIUS)
                    / max(C.FINAL_APPROACH_RADIUS - C.ARRIVE_RADIUS, 1e-6),
                    0.0,
                    1.0,
                )
            )
            forward = C.FINAL_APPROACH_NEAR_ACTION + frac * (
                C.FINAL_APPROACH_ACTION - C.FINAL_APPROACH_NEAR_ACTION
            )

            front = max(self.sonar[i][0], self.sonar[i][7])
            if front > C.FINAL_APPROACH_FRONT_SONAR:
                # 被挡：先倒车，再原地旋转；不再原地不动
                self.final_blocked[i] += 1
                phase = int(self.final_blocked[i]) % C.FINAL_APPROACH_BLOCKED_CYCLE
                if phase < C.FINAL_APPROACH_REVERSE_STEPS:
                    rev = C.FINAL_APPROACH_REVERSE_ACTION
                    actions[i] = [-rev, -rev]
                else:
                    spin_dir = 1.0 if (turn >= 0.0 or abs(turn) < 0.1) else -1.0
                    if abs(turn) < 0.1:
                        spin_dir = 1.0 if phase % 2 == 0 else -1.0
                    spin = spin_dir * C.FINAL_APPROACH_SPIN_ACTION
                    actions[i] = [
                        float(np.clip(-spin, -1.0, 1.0)),
                        float(np.clip(spin, -1.0, 1.0)),
                    ]
            else:
                self.final_blocked[i] = 0
                actions[i] = [
                    float(np.clip(forward - turn, -1.0, 1.0)),
                    float(np.clip(forward + turn, -1.0, 1.0)),
                ]

    def _assign_slots(self):
        if not C.PARK_SLOTS_ENABLED:
            return
        goal = np.array([C.GOAL_X, C.GOAL_Y], dtype=np.float64)
        for i, robot in enumerate(self.robots):
            if self.slot_assignments[i] >= 0:
                continue
            position = np.asarray(robot.getPosition()[:2], dtype=np.float64)
            if np.linalg.norm(position - goal) >= C.ARRIVE_RADIUS:
                continue
            free_slots = [
                s
                for s in range(len(C.PARK_SLOTS))
                if not self.slot_occupied[s]
            ]
            if not free_slots:
                continue
            assigned = int(np.sum(self.slot_occupied))
            if assigned < C.PARK_SLOT_UPPER_COUNT:
                candidates = [
                    s for s in free_slots if s < C.PARK_SLOT_UPPER_COUNT
                ]
            else:
                candidates = [
                    s for s in free_slots if s >= C.PARK_SLOT_UPPER_COUNT
                ]
            if not candidates:
                candidates = free_slots
            best = min(
                candidates,
                key=lambda s: (position[0] - C.PARK_SLOTS[s][0]) ** 2
                + (position[1] - C.PARK_SLOTS[s][1]) ** 2,
            )
            self.slot_assignments[i] = best
            self.slot_occupied[best] = True
            self.slot_staged[i] = False
            self.slot_blocked[i] = 0

    def _apply_parking_slots(self, actions):
        """P1.6：已到达车按最近空车位分配，P 控制开到目标上方一行后停住。"""
        if not C.PARK_SLOTS_ENABLED:
            return
        self._assign_slots()
        goal = np.array([C.GOAL_X, C.GOAL_Y], dtype=np.float64)
        for i, robot in enumerate(self.robots):
            slot = self.slot_assignments[i]
            if slot < 0:
                continue

            slot_target = np.array(C.PARK_SLOTS[slot], dtype=np.float64)
            position = np.asarray(robot.getPosition()[:2], dtype=np.float64)
            goal_distance = float(np.linalg.norm(position - goal))
            slot_distance = float(np.linalg.norm(slot_target - position))

            # 只有“到车位”和“在目标 0.18 m 内”同时满足才停；
            # 否则继续朝车位走，避免停在 0.18 m 外被永久跳过。
            if (
                slot_distance < C.PARK_SLOT_TOLERANCE
                and goal_distance < C.ARRIVE_RADIUS
            ):
                actions[i] = [0.0, 0.0]
                self.slot_blocked[i] = 0
                continue

            # 上方车位两段式：先到车位正下方的 staging 点（仍在 0.18 m 内），
            # 再垂直进位；避免横穿已停好的车位排。
            target = slot_target
            if slot < C.PARK_SLOT_UPPER_COUNT:
                if (
                    self.slot_staged[i]
                    and position[1] < C.PARK_SLOT_STAGING_Y - 0.04
                ):
                    self.slot_staged[i] = False
                if not self.slot_staged[i]:
                    stage = np.array(
                        [slot_target[0], C.PARK_SLOT_STAGING_Y], dtype=np.float64
                    )
                    already_above = (
                        position[1] >= C.PARK_SLOT_STAGING_Y - 0.01
                        and abs(position[0] - slot_target[0])
                        <= C.PARK_SLOT_STAGE_X_TOLERANCE
                    )
                    if (
                        already_above
                        or np.linalg.norm(stage - position)
                        < C.PARK_SLOT_STAGE_TOLERANCE
                    ):
                        self.slot_staged[i] = True
                    else:
                        target = stage

            delta = target - position
            distance = float(np.linalg.norm(delta))
            yaw = self._heading(robot) * np.pi
            cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
            body_x = cos_yaw * delta[0] + sin_yaw * delta[1]
            body_y = -sin_yaw * delta[0] + cos_yaw * delta[1]
            theta = float(np.arctan2(body_y, body_x))
            turn = float(np.clip(C.PARK_SLOT_TURN_GAIN * theta, -1.0, 1.0))
            forward = float(
                min(C.PARK_SLOT_MAX_FORWARD, C.PARK_SLOT_FORWARD_GAIN * distance)
            )

            front = max(self.sonar[i][0], self.sonar[i][7])
            if front > C.PARK_SLOT_FRONT_SONAR:
                # 被挡：先倒车，再原地旋转，循环重试
                self.slot_blocked[i] += 1
                phase = int(self.slot_blocked[i]) % C.PARK_SLOT_BLOCKED_CYCLE
                if phase < C.PARK_SLOT_REVERSE_STEPS:
                    rev = C.PARK_SLOT_REVERSE_ACTION
                    actions[i] = [-rev, -rev]
                else:
                    spin_dir = 1.0 if (turn >= 0.0 or abs(turn) < 0.1) else -1.0
                    if abs(turn) < 0.1:
                        spin_dir = 1.0 if phase % 2 == 0 else -1.0
                    spin = spin_dir * C.PARK_SLOT_SPIN_ACTION
                    actions[i] = [
                        float(np.clip(-spin, -1.0, 1.0)),
                        float(np.clip(spin, -1.0, 1.0)),
                    ]
            else:
                self.slot_blocked[i] = 0
                actions[i] = [
                    float(np.clip(forward - turn, -1.0, 1.0)),
                    float(np.clip(forward + turn, -1.0, 1.0)),
                ]

    # ------------------------------------------------------------------ step
    def step(self, actions):
        actions = np.asarray(actions, dtype=np.float32).reshape(C.NUM_ROBOTS, C.ACTION_DIM)
        actions = np.clip(actions, -1.0, 1.0)

        # 已到达并锁存停车的机器人，动作强制置零，避免在目标点互相挤
        if C.PARK_ON_ARRIVAL:
            actions[self.parked] = 0.0
        self._apply_recovery(actions)
        self._apply_final_approach(actions)
        self._apply_parking_slots(actions)
        applied_actions = actions.copy()

        for i, com in enumerate(self.comm):
            payload = ",".join(f"{v:.4f}" for v in actions[i])
            com["emitter"].send(payload.encode("utf-8"))

        if self.supervisor.step(self.timestep) == -1:
            raise SystemExit

        self.steps += 1

        goal = np.array([C.GOAL_X, C.GOAL_Y], dtype=np.float64)
        positions = np.asarray(
            [robot.getPosition()[:2] for robot in self.robots], dtype=np.float64
        )
        distances = np.linalg.norm(positions - goal, axis=1)
        self.min_dist = np.minimum(self.min_dist, distances)
        newly_arrived = (distances < C.ARRIVE_RADIUS) & (~self.arrived_once)
        if np.any(newly_arrived):
            first_arrivals = newly_arrived & (self.arrival_steps < 0)
            self.arrival_steps[first_arrivals] = self.steps
        geo_distances = self._geodesic_distances(positions)
        self.geo_distances = geo_distances
        self.wall_clearances = np.array(
            [self._wall_clearance(p, self.wall_geometry) for p in positions],
            dtype=np.float64,
        )

        # ---- 轨迹记录 + 信息素时间推进 ----
        for i in range(C.NUM_ROBOTS):
            self.trajectories[i].append(positions[i].copy())
        self.pheromone.tick()

        # ---- 任意一台车首次到达：回填整条轨迹 + 目标点 ----
        newly_arrived = (distances < C.ARRIVE_RADIUS) & (~self.arrived_once)
        if np.any(newly_arrived):
            for i in np.where(newly_arrived)[0]:
                self.pheromone.deposit_path(
                    self.trajectories[i],
                    C.PHEROMONE_ARRIVAL_AMPLITUDE_START,
                    C.PHEROMONE_ARRIVAL_AMPLITUDE_END,
                    C.PHEROMONE_PATH_STRIDE,
                )
            self.pheromone.deposit(
                C.GOAL_X, C.GOAL_Y, C.PHEROMONE_GOAL_AMPLITUDE
            )
            self.arrived_once[newly_arrived] = True
            self.success_trail_exists = True
        if self.first_success_step < 0 and np.any(distances < C.ARRIVE_RADIUS):
            self.first_success_step = self.steps

        # ---- 时间特征（P5：使用测地距离，绕墙时也能正确判断“有进展”） ----
        improved = geo_distances < self.best_dist - C.NO_PROGRESS_BEST_EPS
        self.best_dist[improved] = geo_distances[improved]
        self.no_progress = np.where(improved, 0, self.no_progress + 1)
        self.pos_history_50.append(positions.copy())

        # ---- 卡死检测：窗口内位移 + 同向驱动指令 ----
        self.position_history.append(positions.copy())
        if len(self.position_history) >= C.STUCK_WINDOW:
            displacement = np.linalg.norm(
                positions - self.position_history[0], axis=1
            )
            forward_cmd = np.abs(applied_actions.mean(axis=1))
            stuck = (displacement < C.STUCK_DISTANCE) & (forward_cmd > 0.2)
        else:
            stuck = np.zeros(C.NUM_ROBOTS, dtype=bool)

        # ---- 成功判定 ----
        all_arrived = bool(np.all(distances < C.ARRIVE_RADIUS))
        self.hold = self.hold + 1 if all_arrived else 0
        success = self.hold >= C.HOLD_STEPS_FOR_SUCCESS
        timeout = self.steps >= C.MAX_STEPS
        done = success or timeout

        # ---- 全队成功时再加强一次 ----
        if success:
            for i in range(C.NUM_ROBOTS):
                if distances[i] < C.ARRIVE_RADIUS:
                    self.pheromone.deposit_path(
                        self.trajectories[i],
                        C.PHEROMONE_ARRIVAL_AMPLITUDE_START,
                        C.PHEROMONE_ARRIVAL_AMPLITUDE_END,
                        C.PHEROMONE_PATH_STRIDE,
                    )
            self.pheromone.deposit(
                C.GOAL_X, C.GOAL_Y, C.PHEROMONE_GOAL_AMPLITUDE
            )
            self.success_trail_exists = True

        # ---- 观测（包含更新后的信息素/时间特征） ----
        obs = self._read_obs()

        # ---- 碰撞 ----
        collision_flags = self._collision_flags()
        if self.steps <= C.RESET_WARMUP_STEPS:
            # 出生位置可能与墙/彼此重叠，前几步只同步碰撞状态、不计碰撞
            self.in_contact = collision_flags.astype(bool)
            collision_events = np.zeros(C.NUM_ROBOTS, dtype=np.float32)
        else:
            collision_events = self._collision_events(collision_flags)
            self.collision_counts += (collision_events > 0).astype(np.int32)

        # ---- 停车锁存（默认关闭） ----
        if C.PARK_ON_ARRIVAL:
            inside = distances < C.PARK_RADIUS
            self.arrival_hold = np.where(inside, self.arrival_hold + 1, 0)
            self.parked = self.arrival_hold >= C.PARK_STEPS
            stuck = stuck & (~self.parked)
        self.stuck_flags = stuck.astype(np.float32)
        self.stuck_counts += stuck.astype(np.int32)

        # ---- 时间尺度卡死事件计数（日志用） ----
        no_progress_stuck = (self.no_progress > 100) & (~self.parked)
        self.stuck_events += int(np.sum(no_progress_stuck & (~self.stuck_prev)))
        self.stuck_prev = no_progress_stuck

        rewards = self._reward(
            distances, geo_distances, collision_events, success, self.stuck_flags
        )

        info = {
            "steps": self.steps,
            "success": success,
            "timeout": timeout,
            "distances": distances,
            "geodesic_distances": geo_distances,
            "wall_clearances": self.wall_clearances,
            "arrived": distances < C.ARRIVE_RADIUS,
            "collisions": self.episode_collisions,
            "collision_events": collision_events,
            "applied_actions": applied_actions,
            "parked": self.parked.copy(),
            "stuck": self.stuck_flags.copy(),
            "first_success_step": self.first_success_step,
            "stuck_events": self.stuck_events,
            "trail_exists": self.success_trail_exists,
            "recovery_events": self.recovery_events,
            "recovery_active": int(np.sum(self.recovery_phase > 0)),
            "slots": int(np.sum(self.slot_assignments >= 0)),
            "arrival_steps": self.arrival_steps.copy(),
            "min_dist": self.min_dist.copy(),
            "recovery_counts": self.recovery_counts.copy(),
            "stuck_counts": self.stuck_counts.copy(),
            "collision_counts": self.collision_counts.copy(),
            "slot_assignments": self.slot_assignments.copy(),
            "slot_occupied": self.slot_occupied.copy(),
            "ever_arrived": self.arrived_once.copy(),
        }
        self.prev_dist = distances
        self.prev_geo = geo_distances
        return obs, rewards, done, info

    # ------------------------------------------------------------------ 观测 / 奖励
    def _read_obs(self):
        for i, com in enumerate(self.comm):
            receiver = com["receiver"]
            latest = None
            while receiver.getQueueLength() > 0:
                latest = receiver.getString()
                receiver.nextPacket()
            if latest is None:
                continue
            try:
                values = [float(v) for v in latest.split(",")]
            except ValueError:
                continue
            if len(values) >= C.SONAR_COUNT:
                self.sonar[i] = values[: C.SONAR_COUNT]

        positions = np.asarray(
            [robot.getPosition()[:2] for robot in self.robots], dtype=np.float64
        )
        goal = np.array([C.GOAL_X, C.GOAL_Y], dtype=np.float64)
        distances = np.linalg.norm(positions - goal, axis=1)
        arrived_frac = float(np.mean(distances < C.ARRIVE_RADIUS))

        obs = np.zeros((C.NUM_ROBOTS, self.obs_dim), dtype=np.float32)
        for i, robot in enumerate(self.robots):
            position = positions[i]
            if C.REFERENCE_OBS:
                # 参考仓：dx = targetx - x/0.97，dy = targety - y/0.97
                dx = C.GOAL_X - position[0] / C.POSITION_NORM
                dy = C.GOAL_Y - position[1] / C.POSITION_NORM
            else:
                dx = (C.GOAL_X - position[0]) / C.POSITION_NORM
                dy = (C.GOAL_Y - position[1]) / C.POSITION_NORM

            if C.REFERENCE_OBS:
                # 复刻参考仓：0..1023 -> [-1,1]（clip），再按 0.6 二值化为 ±1；
                # 朝向保持 0..2π，而不是归一化到 [-1,1]
                ref_sonar = np.clip(2.0 * self.sonar[i] / 1023.0 - 1.0, -1.0, 1.0)
                obs[i, : C.SONAR_COUNT] = np.where(ref_sonar >= 0.6, 1.0, -1.0)
                rotation = robot.getField("rotation").getSFRotation()
                angle = rotation[3]
                obs[i, 10] = (
                    angle % (2 * np.pi)
                    if rotation[2] > 0
                    else ((-angle) % (2 * np.pi))
                )
            else:
                if C.BINARIZE_SONAR:
                    # 与参考仓一致：0..1023 -> [-1,1]，再按 0.6 阈值二值化 ±1
                    ref_sonar = np.clip(
                        2.0 * self.sonar[i] / 1023.0 - 1.0, -1.0, 1.0
                    )
                    normalized_sonar = np.where(
                        ref_sonar >= C.SONAR_BIN_THRESHOLD, 1.0, -1.0
                    )
                else:
                    normalized_sonar = np.clip(
                        self.sonar[i] / C.SONAR_MAX, 0.0, 1.0
                    )
                obs[i, : C.SONAR_COUNT] = normalized_sonar
                obs[i, 10] = self._heading(robot)

            obs[i, 8] = dx
            obs[i, 9] = dy

            if C.REFERENCE_OBS:
                continue

            # ---- P0 群体特征 ----
            yaw = self._heading(robot) * np.pi
            cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)

            # 时间特征
            obs[i, 11] = min(self.no_progress[i] / C.NO_PROGRESS_NORM, 1.0)
            regret = (self.geo_distances[i] - self.best_dist[i]) / C.REGRET_NORM
            obs[i, 12] = float(np.clip(regret, 0.0, 1.0))
            if len(self.pos_history_50) >= 2:
                displacement = np.linalg.norm(
                    self.pos_history_50[-1][i] - self.pos_history_50[0][i]
                )
            else:
                displacement = 0.0
            obs[i, 13] = float(
                np.clip(displacement / C.DISPLACEMENT_NORM, 0.0, 1.0)
            )

            # 信息素扩散场：浓度 + 浓度上升方向（车身系单位向量）
            concentration, ascent_x, ascent_y = self.pheromone.field_and_gradient(
                position[0], position[1]
            )
            body_ax = cos_yaw * ascent_x + sin_yaw * ascent_y
            body_ay = -sin_yaw * ascent_x + cos_yaw * ascent_y
            obs[i, 14] = float(np.clip(body_ax, -1.0, 1.0))
            obs[i, 15] = float(np.clip(body_ay, -1.0, 1.0))
            obs[i, 16] = float(
                np.clip(concentration / C.PHEROMONE_CONC_NORM, 0.0, 1.0)
            )
            obs[i, 17] = 1.0 if self.success_trail_exists else 0.0

            # 最近队友
            others = [j for j in range(C.NUM_ROBOTS) if j != i]
            rel = positions[others] - positions[i]
            mate_distances = np.linalg.norm(rel, axis=1)
            nearest = int(np.argmin(mate_distances))
            mate_rel = rel[nearest]
            mate_dx = cos_yaw * mate_rel[0] + sin_yaw * mate_rel[1]
            mate_dy = -sin_yaw * mate_rel[0] + cos_yaw * mate_rel[1]
            obs[i, 18] = float(np.clip(mate_dx / C.MATE_DIST_NORM, -1.0, 1.0))
            obs[i, 19] = float(np.clip(mate_dy / C.MATE_DIST_NORM, -1.0, 1.0))
            obs[i, 20] = float(
                np.clip(mate_distances[nearest] / C.MATE_DIST_NORM, 0.0, 1.0)
            )

            # 团队到达比例
            obs[i, 21] = arrived_frac

        return obs

    @staticmethod
    def _heading(robot):
        rotation = robot.getField("rotation").getSFRotation()
        angle = rotation[3]
        if rotation[2] < 0:  # 轴向 -z 时等价于绕 +z 转 -angle
            angle = -angle
        return wrap_to_pi(angle) / np.pi  # [-1, 1]

    @staticmethod
    def _distances(obs):
        dx = obs[:, 8].astype(np.float64) * C.POSITION_NORM
        dy = obs[:, 9].astype(np.float64) * C.POSITION_NORM
        return np.sqrt(dx * dx + dy * dy)

    def _geodesic_distances(self, positions):
        positions = np.asarray(positions, dtype=np.float64)
        if C.REWARD_GEODESIC:
            return self.goal_field.distances(positions)
        goal = np.array([C.GOAL_X, C.GOAL_Y], dtype=np.float64)
        return np.linalg.norm(positions - goal, axis=1)

    def _reward(
        self,
        distances,
        geo_distances,
        collision_events,
        success=False,
        stuck_flags=None,
    ):
        # P5：势能差奖励 Φ(s')-Φ(s)，Φ=-d_geo；绕墙最短路径进度，来回抵消。
        progress = (self.prev_geo - geo_distances) * C.REWARD_PROGRESS_SCALE
        team_progress = (
            (float(np.mean(self.prev_geo)) - float(np.mean(geo_distances)))
            * C.REWARD_TEAM_PROGRESS_SCALE
        )
        # 专门奖励“最差那台”的测地距离下降，逼策略去救掉队的
        worst_progress = (
            float(np.max(self.prev_geo)) - float(np.max(geo_distances))
        ) * C.REWARD_TEAM_WORST_SCALE
        spread = float(np.std(distances))
        arrived = (distances < C.ARRIVE_RADIUS).astype(np.float32)
        sonar_load = np.clip(self.sonar / C.SONAR_MAX, 0.0, 1.0).sum(axis=1)
        # 墙附近负奖励：离墙越近扣得越多（只在 MARGIN 内生效）
        wall_penalty = C.REWARD_WALL_CLEARANCE_PENALTY * np.clip(
            (C.WALL_CLEARANCE_MARGIN - self.wall_clearances)
            / C.WALL_CLEARANCE_MARGIN,
            0.0,
            1.0,
        )
        rewards = (
            progress
            + team_progress
            + worst_progress
            - wall_penalty
            - C.REWARD_TIME_PENALTY
            - C.REWARD_SONAR_PENALTY * sonar_load
            - C.REWARD_TEAM_SPREAD_PENALTY * spread
            + (C.REWARD_ARRIVAL_BONUS + C.REWARD_STAY_BONUS) * arrived
            - C.REWARD_COLLISION_PENALTY * collision_events
        )
        if stuck_flags is not None:
            rewards = rewards - C.REWARD_STUCK_PENALTY * stuck_flags
        if success:
            rewards = rewards + C.REWARD_SUCCESS_BONUS * (
                1.0 - self.steps / C.MAX_STEPS
            )
        return rewards.astype(np.float32)

    # ------------------------------------------------------------------ 碰撞
    def _collision_flags(self):
        """几何碰撞判定：机身半径 vs 墙矩形 / 机器人间距 / 场地边界。"""
        positions = np.asarray(
            [robot.getPosition()[:2] for robot in self.robots], dtype=np.float64
        )
        flags = np.zeros(C.NUM_ROBOTS, dtype=np.float32)

        # 机器人互撞
        for i in range(C.NUM_ROBOTS):
            for j in range(i + 1, C.NUM_ROBOTS):
                if np.linalg.norm(positions[i] - positions[j]) < C.ROBOT_ROBOT_COLLISION_DIST:
                    flags[i] = 1.0
                    flags[j] = 1.0

        # 与 7 面墙：把机器人坐标转到墙的局部系，算点到矩形的距离
        for wall in self.walls:
            wall_position = wall.getPosition()
            rotation = wall.getField("rotation").getSFRotation()
            yaw = rotation[3] if rotation[2] >= 0 else -rotation[3]
            cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
            rel_x = positions[:, 0] - wall_position[0]
            rel_y = positions[:, 1] - wall_position[1]
            local_x = cos_yaw * rel_x + sin_yaw * rel_y
            local_y = -sin_yaw * rel_x + cos_yaw * rel_y
            dx = np.maximum(np.abs(local_x) - C.WALL_HALF_X, 0.0)
            dy = np.maximum(np.abs(local_y) - C.WALL_HALF_Y, 0.0)
            distance = np.sqrt(dx * dx + dy * dy)
            flags[distance < C.ROBOT_RADIUS] = 1.0

        # 与场地边界
        margin = C.ARENA_INNER_HALF - np.maximum(
            np.abs(positions[:, 0]), np.abs(positions[:, 1])
        )
        flags[margin < C.ROBOT_RADIUS] = 1.0

        if os.environ.get("NAV_DEBUG_COLLISIONS") == "1":
            print(
                f"[collision] flags={flags} pos={np.round(positions, 3).tolist()}",
                flush=True,
            )
        self.last_collision_flags = flags
        return flags

    def _collision_events(self, contact_counts):
        events = contact_counts.astype(bool) & (~self.in_contact)
        self.in_contact = contact_counts.astype(bool)
        self.episode_collisions += int(events.sum())
        return events.astype(np.float32)


# ---------------------------------------------------------------------- 评估 / 训练
def evaluate(env, agent, episodes=C.EVAL_EPISODES):
    rows = []
    for _ in range(episodes):
        obs = env.reset()
        while True:
            actions = agent.choose_actions(obs, deterministic=True)
            obs, _, done, info = env.step(actions)
            if done:
                break
        arrived = info["arrived"]
        rows.append(
            {
                "steps": info["steps"],
                "success": float(bool(info["success"])),
                "arrived_frac": float(np.mean(arrived)),
                "collisions": int(info["collisions"]),
                "first_success_step": int(info["first_success_step"]),
                "stuck_events": int(info["stuck_events"]),
                "recovery_events": int(info["recovery_events"]),
            }
        )
        if os.environ.get("NAV_DEBUG_EVAL") == "1" and obs.shape[1] > 11:
            print(
                f"[eval-obs] dist={np.round(info['distances'], 2)} "
                f"ascent={np.round(obs[:, 14:16], 2).tolist()} "
                f"conc={np.round(obs[:, 16], 2).tolist()} "
                f"trail={int(obs[0, 17])} "
                f"arrived_frac_obs={np.round(obs[:, 21], 2).tolist()}",
                flush=True,
            )
        print(
            f"[eval-ep] ep={len(rows)} steps={info['steps']} "
            f"dist={np.round(info['distances'], 3)} "
            f"arrived={int(np.sum(info['arrived']))} coll={info['collisions']} "
            f"first_succ={info['first_success_step']} stuck={info['stuck_events']} "
            f"rec={info['recovery_events']} slots={info['slots']}",
            flush=True,
        )

    steps = float(np.mean([r["steps"] for r in rows]))
    collisions = float(np.mean([r["collisions"] for r in rows]))
    arrived_frac = float(np.mean([r["arrived_frac"] for r in rows]))
    success_rate = float(np.mean([r["success"] for r in rows]))
    first_success_steps = [
        r["first_success_step"] if r["first_success_step"] >= 0 else C.MAX_STEPS
        for r in rows
    ]
    mean_first_success = float(np.mean(first_success_steps))
    mean_stuck_events = float(np.mean([r["stuck_events"] for r in rows]))
    mean_recovery_events = float(np.mean([r["recovery_events"] for r in rows]))
    # 贴近评分标准的代理分数：40% 到达 + 40% 无碰撞 + 20% 步数。
    # 碰撞分乘以到达比例，避免“原地不动、0 碰撞”被误判成高分。
    collision_score = arrived_frac * max(0.0, 1.0 - collisions / 5.0)
    score = (
        0.4 * arrived_frac
        + 0.4 * collision_score
        + 0.2 * max(0.0, 1.0 - steps / C.MAX_STEPS)
    )
    return {
        "success_rate": success_rate,
        "arrived_frac": arrived_frac,
        "mean_collisions": collisions,
        "mean_steps": steps,
        "mean_first_success_step": mean_first_success,
        "mean_stuck_events": mean_stuck_events,
        "mean_recovery_events": mean_recovery_events,
        "score": float(score),
    }


def _append_row(path, row):
    ensure_dir(os.path.dirname(path) or ".")
    exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def train(env):
    ensure_dir(C.MODEL_DIR)
    ensure_dir(C.LOG_DIR)

    agent = SAC(
        C.OBS_DIM,
        C.ACTION_DIM,
        max_action=1.0,
        hidden=C.HIDDEN,
        lr=C.LR,
        gamma=C.GAMMA,
        tau=C.TAU,
        batch_size=C.BATCH_SIZE,
        alpha_min=C.ALPHA_MIN,
    )
    if C.INIT_MODEL:
        init_path = C.INIT_MODEL
        if not os.path.isabs(init_path):
            init_path = os.path.join(C.PROJECT_ROOT, init_path)
        if os.path.exists(init_path):
            agent.load(init_path)
            print(f"[train] resumed from {init_path}", flush=True)
        else:
            print(f"[train] INIT_MODEL not found: {init_path}", flush=True)
    buffer = ReplayBuffer(C.OBS_DIM, C.ACTION_DIM, max_size=C.REPLAY_SIZE)
    action_rng = np.random.default_rng(C.SEED + 12345)

    total_steps = 0
    episode = 0
    last_eval = 0
    last_save = 0
    best_score = -np.inf
    learn_stats = {}
    train_csv = os.path.join(C.LOG_DIR, "train_log.csv")
    eval_csv = os.path.join(C.LOG_DIR, "eval_log.csv")
    t0 = time.time()

    print(
        f"[train] device={agent.device} obs_dim={C.OBS_DIM} action_dim={C.ACTION_DIM} "
        f"max_steps={C.MAX_TRAIN_STEPS} random_steps={C.RANDOM_STEPS}",
        flush=True,
    )

    try:
        while total_steps < C.MAX_TRAIN_STEPS:
            episode += 1
            obs = env.reset()
            episode_return = np.zeros(C.NUM_ROBOTS, dtype=np.float64)

            while True:
                if total_steps < C.RANDOM_STEPS:
                    actions = action_rng.uniform(
                        -1.0, 1.0, size=(C.NUM_ROBOTS, C.ACTION_DIM)
                    ).astype(np.float32)
                else:
                    actions = agent.choose_actions(obs)

                next_obs, rewards, done, info = env.step(actions)
                # 只有“全部到达”是真正终止；超时按截断处理，继续 bootstrap。
                # 存入实际执行的动作（已到达停车的机器人动作为 0）
                applied_actions = info["applied_actions"]
                terminal = 1.0 if info["success"] else 0.0
                for i in range(C.NUM_ROBOTS):
                    buffer.store(
                        obs[i], applied_actions[i], rewards[i], next_obs[i], terminal
                    )

                episode_return += rewards
                obs = next_obs
                total_steps += 1

                if total_steps >= C.RANDOM_STEPS and total_steps % C.LEARN_EVERY == 0:
                    stats = agent.learn(buffer)
                    if stats:
                        learn_stats = stats

                if done:
                    break

            row = {
                "episode": episode,
                "total_steps": total_steps,
                "episode_steps": info["steps"],
                "return_mean": float(np.mean(episode_return)),
                "return_sum": float(np.sum(episode_return)),
                "success": int(bool(info["success"])),
                "arrived_frac": float(np.mean(info["arrived"])),
                "collisions": int(info["collisions"]),
                "first_success_step": int(info["first_success_step"]),
                "stuck_events": int(info["stuck_events"]),
                "recovery_events": int(info["recovery_events"]),
                "critic_loss": learn_stats.get("critic_loss", ""),
                "actor_loss": learn_stats.get("actor_loss", ""),
                "alpha": learn_stats.get("alpha", ""),
            }
            _append_row(train_csv, row)
            print(
                f"[train] ep={episode} steps={total_steps} ep_len={info['steps']} "
                f"ret={row['return_mean']:.2f} success={row['success']} "
                f"arrived={row['arrived_frac']:.2f} coll={row['collisions']} "
                f"first_succ={row['first_success_step']} stuck={row['stuck_events']} "
                f"alpha={row['alpha']}",
                flush=True,
            )

            if total_steps - last_eval >= C.EVAL_EVERY:
                last_eval = total_steps
                metrics = evaluate(env, agent, C.EVAL_EPISODES)
                metrics["total_steps"] = total_steps
                _append_row(eval_csv, metrics)
                print(f"[eval] steps={total_steps} {metrics}", flush=True)
                agent.save(os.path.join(C.MODEL_DIR, "latest.pt"))
                if metrics["score"] > best_score:
                    best_score = metrics["score"]
                    agent.save(os.path.join(C.MODEL_DIR, "best.pt"))
                    print(f"[eval] new best score={best_score:.3f}", flush=True)

            if total_steps - last_save >= C.SAVE_EVERY:
                last_save = total_steps
                agent.save(os.path.join(C.MODEL_DIR, f"step_{total_steps}.pt"))

        agent.save(os.path.join(C.MODEL_DIR, "final.pt"))
        print(f"[train] finished in {time.time() - t0:.1f}s", flush=True)
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        env.close(1)
        raise
    else:
        env.close(0)


def train_mappo(env):
    """MAPPO：共享 actor（局部 22 维）+ 集中 critic（5×22 联合观测，团队奖励）。"""
    ensure_dir(C.MODEL_DIR)
    ensure_dir(C.LOG_DIR)

    agent = MAPPO(
        C.OBS_DIM,
        C.ACTION_DIM,
        C.MAPPO_GLOBAL_DIM,
        hidden=C.MAPPO_HIDDEN,
        lr=C.MAPPO_LR,
        gamma=C.MAPPO_GAMMA,
        gae_lambda=C.MAPPO_LAMBDA,
        clip=C.MAPPO_CLIP,
        epochs=C.MAPPO_EPOCHS,
        minibatch=C.MAPPO_MINIBATCH,
        entropy_coef=C.MAPPO_ENTROPY,
        value_coef=C.MAPPO_VALUE_COEF,
    )

    if C.INIT_MODEL:
        init_path = C.INIT_MODEL
        if not os.path.isabs(init_path):
            init_path = os.path.join(C.PROJECT_ROOT, init_path)
        if os.path.exists(init_path):
            agent.load(init_path)
            print(f"[mappo] resumed from {init_path} at step {C.INIT_STEPS}", flush=True)
        else:
            print(f"[mappo] INIT_MODEL not found: {init_path}", flush=True)

    total_steps = C.INIT_STEPS
    episode = 0
    last_eval = (total_steps // C.EVAL_EVERY) * C.EVAL_EVERY
    last_save = (total_steps // C.SAVE_EVERY) * C.SAVE_EVERY
    best_score = -np.inf
    stats = {"actor_loss": 0.0, "value_loss": 0.0}
    train_csv = os.path.join(C.LOG_DIR, "train_log.csv")
    eval_csv = os.path.join(C.LOG_DIR, "eval_log.csv")
    t0 = time.time()
    obs = env.reset()
    ep_return = np.zeros(C.NUM_ROBOTS, dtype=np.float64)
    ep_steps = 0

    print(
        f"[mappo] device={agent.device} obs_dim={C.OBS_DIM} "
        f"global_dim={C.MAPPO_GLOBAL_DIM} rollout={C.MAPPO_ROLLOUT_STEPS} "
        f"epochs={C.MAPPO_EPOCHS} max_steps={C.MAX_TRAIN_STEPS}",
        flush=True,
    )

    try:
        while total_steps < C.MAX_TRAIN_STEPS:
            T = C.MAPPO_ROLLOUT_STEPS
            obs_buf = np.zeros((T, C.NUM_ROBOTS, C.OBS_DIM), dtype=np.float32)
            glob_buf = np.zeros((T, C.MAPPO_GLOBAL_DIM), dtype=np.float32)
            act_buf = np.zeros((T, C.NUM_ROBOTS, C.ACTION_DIM), dtype=np.float32)
            logp_buf = np.zeros((T, C.NUM_ROBOTS), dtype=np.float32)
            team_buf = np.zeros(T, dtype=np.float32)
            val_buf = np.zeros(T, dtype=np.float32)
            next_val_buf = np.zeros(T, dtype=np.float32)
            done_buf = np.zeros(T, dtype=np.float32)
            term_buf = np.zeros(T, dtype=np.float32)
            actual_T = 0

            for t in range(T):
                if total_steps >= C.MAX_TRAIN_STEPS:
                    break
                obs_buf[t] = obs
                global_obs = obs.reshape(-1)
                glob_buf[t] = global_obs
                actions, logprobs = agent.sample_actions(obs)
                val_buf[t] = float(agent.value_of(global_obs)[0])
                next_obs, rewards, done, info = env.step(actions)
                next_val_buf[t] = float(agent.value_of(next_obs.reshape(-1))[0])
                act_buf[t] = actions
                logp_buf[t] = logprobs
                team_buf[t] = float(np.mean(rewards))
                done_buf[t] = 1.0 if done else 0.0
                term_buf[t] = 1.0 if info["success"] else 0.0
                actual_T = t + 1
                ep_return += rewards
                ep_steps += 1
                total_steps += 1

                if done:
                    episode += 1
                    row = {
                        "episode": episode,
                        "total_steps": total_steps,
                        "episode_steps": info["steps"],
                        "return_mean": float(np.mean(ep_return)),
                        "success": int(bool(info["success"])),
                        "arrived_frac": float(np.mean(info["arrived"])),
                        "collisions": int(info["collisions"]),
                        "first_success_step": int(info["first_success_step"]),
                        "stuck_events": int(info["stuck_events"]),
                        "recovery_events": int(info["recovery_events"]),
                        "actor_loss": stats["actor_loss"],
                        "value_loss": stats["value_loss"],
                    }
                    _append_row(train_csv, row)
                    print(
                        f"[mappo] ep={episode} steps={total_steps} "
                        f"ep_len={info['steps']} ret={row['return_mean']:.2f} "
                        f"success={row['success']} arrived={row['arrived_frac']:.2f} "
                        f"coll={row['collisions']}",
                        flush=True,
                    )
                    obs = env.reset()
                    ep_return = np.zeros(C.NUM_ROBOTS, dtype=np.float64)
                    ep_steps = 0
                else:
                    obs = next_obs

            if actual_T > 0:
                stats = agent.update(
                    obs_buf[:actual_T],
                    glob_buf[:actual_T],
                    act_buf[:actual_T],
                    logp_buf[:actual_T],
                    team_buf[:actual_T],
                    val_buf[:actual_T],
                    next_val_buf[:actual_T],
                    done_buf[:actual_T],
                    term_buf[:actual_T],
                )

            if total_steps - last_eval >= C.EVAL_EVERY:
                last_eval = total_steps
                metrics = evaluate(env, agent, C.EVAL_EPISODES)
                metrics["total_steps"] = total_steps
                _append_row(eval_csv, metrics)
                print(f"[mappo-eval] steps={total_steps} {metrics}", flush=True)
                agent.save(os.path.join(C.MODEL_DIR, "latest.pt"))
                if metrics["score"] > best_score:
                    best_score = metrics["score"]
                    agent.save(os.path.join(C.MODEL_DIR, "best.pt"))
                    print(f"[mappo-eval] new best score={best_score:.3f}", flush=True)
                # evaluate() 会 reset/跑完若干局，回到训练前重新开局
                obs = env.reset()
                ep_return = np.zeros(C.NUM_ROBOTS, dtype=np.float64)
                ep_steps = 0

            if total_steps - last_save >= C.SAVE_EVERY:
                last_save = total_steps
                agent.save(os.path.join(C.MODEL_DIR, f"step_{total_steps}.pt"))

        agent.save(os.path.join(C.MODEL_DIR, "final.pt"))
        print(f"[mappo] finished in {time.time() - t0:.1f}s", flush=True)
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        env.close(1)
        raise
    else:
        env.close(0)


def run_eval(env):
    ensure_dir(C.MODEL_DIR)
    ensure_dir(C.LOG_DIR)
    agent = SAC(C.OBS_DIM, C.ACTION_DIM, max_action=1.0, hidden=C.HIDDEN)
    path = os.environ.get("NAV_MODEL_PATH", "").strip()
    if path:
        if not os.path.isabs(path):
            path = os.path.join(C.PROJECT_ROOT, path)
    else:
        path = os.path.join(C.MODEL_DIR, "latest.pt")
    if os.path.exists(path):
        import torch
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if os.environ.get("NAV_ACTOR_ONLY", "0") == "1" or "critic_target" not in checkpoint:
            agent.load_actor(path)
        else:
            agent.load(path)
        print(f"[eval] loaded {path}", flush=True)
    else:
        print(f"[eval] {path} 不存在，使用随机初始化策略", flush=True)

    metrics = evaluate(env, agent, C.EVAL_EPISODES)
    print(f"[eval] {metrics}", flush=True)
    # 单独评估写到独立文件，避免和训练期间的 eval_log.csv（含 total_steps）混用表头
    _append_row(os.path.join(C.LOG_DIR, "eval_standalone.csv"), metrics)
    env.close()


def run_diagnose(env):
    """评估并保存逐局/逐车诊断信息（JSONL），用于分析未到达车辆。"""
    ensure_dir(C.LOG_DIR)
    agent = SAC(C.OBS_DIM, C.ACTION_DIM, max_action=1.0, hidden=C.HIDDEN)
    path = os.environ.get("NAV_MODEL_PATH", "").strip()
    if path:
        if not os.path.isabs(path):
            path = os.path.join(C.PROJECT_ROOT, path)
    else:
        path = os.path.join(C.MODEL_DIR, "latest.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if os.environ.get("NAV_ACTOR_ONLY", "0") == "1" or "critic_target" not in checkpoint:
        agent.load_actor(path)
    else:
        agent.load(path)
    print(f"[diag] loaded {path}", flush=True)

    episodes = int(os.environ.get("NAV_EVAL_EPISODES", "10"))
    out_path = os.environ.get("NAV_DIAG_PATH", "").strip()
    if not out_path:
        out_path = os.path.join(C.LOG_DIR, "diagnose.jsonl")
    elif not os.path.isabs(out_path):
        out_path = os.path.join(C.PROJECT_ROOT, out_path)
    ensure_dir(os.path.dirname(out_path) or ".")
    stride = max(1, int(os.environ.get("NAV_DIAG_STRIDE", "20")))
    print(
        f"[diag] episodes={episodes} geodesic={C.REWARD_GEODESIC} out={out_path}",
        flush=True,
    )

    goal = np.array([C.GOAL_X, C.GOAL_Y], dtype=np.float64)
    with open(out_path, "w", encoding="utf-8") as f:
        for ep in range(episodes):
            obs = env.reset()
            while True:
                actions = agent.choose_actions(obs, deterministic=True)
                obs, _, done, info = env.step(actions)
                if done:
                    break

            positions = np.asarray(
                [robot.getPosition()[:2] for robot in env.robots],
                dtype=np.float64,
            )
            walls = env.wall_geometry
            spawn = env.spawn_positions
            # 轨迹采样（每 stride 步一个点，保留终点）
            trajectories = []
            path_lengths = np.zeros(C.NUM_ROBOTS, dtype=np.float64)
            for i in range(C.NUM_ROBOTS):
                pts = env.trajectories[i]
                arr = np.asarray(pts, dtype=np.float64) if pts else np.zeros((0, 2))
                if len(arr) >= 2:
                    path_lengths[i] = float(
                        np.sum(np.linalg.norm(np.diff(arr[:, :2], axis=0), axis=1))
                    )
                sampled = arr[::stride, :2].tolist()
                if len(arr) > 0:
                    last = arr[-1, :2].tolist()
                    if not sampled or not np.allclose(sampled[-1], last):
                        sampled.append(last)
                trajectories.append(sampled)

            final_reachable = [
                bool(env.goal_field.reachable(p[0], p[1])) for p in positions
            ]
            spawn_reachable = [
                bool(env.goal_field.reachable(p[0], p[1])) for p in spawn
            ]
            final_free = [
                bool(env.goal_field.in_free_cell(p[0], p[1])) for p in positions
            ]
            spawn_free = [
                bool(env.goal_field.in_free_cell(p[0], p[1])) for p in spawn
            ]
            clearance = [
                float(env._wall_clearance(p, walls)) for p in positions
            ]
            nearest_other = []
            for i in range(C.NUM_ROBOTS):
                others = [j for j in range(C.NUM_ROBOTS) if j != i]
                nearest_other.append(
                    float(np.min(np.linalg.norm(positions[others] - positions[i], axis=1)))
                )

            record = {
                "episode": ep + 1,
                "success": bool(info["success"]),
                "steps": int(info["steps"]),
                "collisions": int(info["collisions"]),
                "first_success_step": int(info["first_success_step"]),
                "stuck_events": int(info["stuck_events"]),
                "recovery_events": int(info["recovery_events"]),
                "slots": int(info["slots"]),
                "walls": [list(map(float, w)) for w in walls],
                "spawn": spawn.tolist(),
                "final_positions": positions.tolist(),
                "distances": info["distances"].tolist(),
                "geodesic_distances": info["geodesic_distances"].tolist(),
                "min_dist": info["min_dist"].tolist(),
                "arrived": info["arrived"].tolist(),
                "ever_arrived": info["ever_arrived"].tolist(),
                "arrival_steps": info["arrival_steps"].tolist(),
                "recovery_counts": info["recovery_counts"].tolist(),
                "stuck_counts": info["stuck_counts"].tolist(),
                "collision_counts": info["collision_counts"].tolist(),
                "slot_assignments": info["slot_assignments"].tolist(),
                "slot_occupied": info["slot_occupied"].tolist(),
                "final_reachable": final_reachable,
                "spawn_reachable": spawn_reachable,
                "final_free_cell": final_free,
                "spawn_free_cell": spawn_free,
                "final_wall_clearance": clearance,
                "final_nearest_other": nearest_other,
                "path_lengths": path_lengths.tolist(),
                "trajectories": trajectories,
            }
            f.write(json.dumps(record) + "\n")
            f.flush()
            print(
                f"[diag] ep={record['episode']} success={int(record['success'])} "
                f"steps={record['steps']} arrived={int(np.sum(info['arrived']))} "
                f"dist={np.round(info['distances'], 2).tolist()} "
                f"arr_steps={info['arrival_steps'].tolist()} "
                f"rec={info['recovery_counts'].tolist()} "
                f"stuck={info['stuck_counts'].tolist()} "
                f"coll={info['collision_counts'].tolist()} "
                f"reach={final_reachable}",
                flush=True,
            )
    print(f"[diag] wrote {out_path}", flush=True)
    env.close()


def run_reference_eval(env):
    """加载参考仓的 actor 权重，用参考仓的观测约定直接实测。"""
    import torch
    from networks import Actor

    if not C.REFERENCE_OBS:
        raise RuntimeError("eval_ref 需要同时设置 NAV_REFERENCE_OBS=1")

    # 参考仓对比只跑纯 actor，关掉我们自己的规则层，避免动作被覆盖
    C.RECOVERY_ENABLED = False
    C.FINAL_APPROACH_ENABLED = False
    C.PARK_SLOTS_ENABLED = False
    C.PARK_ON_ARRIVAL = False

    default_path = os.path.join(
        os.path.dirname(C.PROJECT_ROOT),
        "nav_task-main",
        "juji-chanjing - dongtai",
        "controllers",
        "supervisor_manager",
        "models",
        "saved",
        "sac_mid",
        "actor_sac",
    )
    path = os.environ.get("NAV_REF_ACTOR", default_path)
    if not os.path.isabs(path):
        path = os.path.join(C.PROJECT_ROOT, path)
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    actor = Actor(C.REF_OBS_DIM, C.ACTION_DIM, C.HIDDEN, 1.0)
    actor.load_state_dict(torch.load(path, map_location="cpu", weights_only=False))
    actor.eval()
    episodes = int(os.environ.get("NAV_REF_EPISODES", "10"))
    print(
        f"[ref-eval] actor={path} reference_obs={C.REFERENCE_OBS} episodes={episodes}",
        flush=True,
    )

    rows = []
    for ep in range(episodes):
        obs = env.reset()
        while True:
            with torch.no_grad():
                action, _ = actor(
                    torch.as_tensor(obs, dtype=torch.float32),
                    deterministic=True,
                    with_logprob=False,
                )
            obs, rewards, done, info = env.step(action.numpy())
            if done:
                break
        row = {
            "episode": ep + 1,
            "steps": int(info["steps"]),
            "success": int(bool(info["success"])),
            "arrived_frac": float(np.mean(info["arrived"])),
            "collisions": int(info["collisions"]),
            "min_distance": float(np.min(info["distances"])),
            "mean_distance": float(np.mean(info["distances"])),
        }
        rows.append(row)
        print(f"[ref-eval] {row}", flush=True)

    summary = {
        "episodes": episodes,
        "success_rate": float(np.mean([r["success"] for r in rows])),
        "arrived_frac": float(np.mean([r["arrived_frac"] for r in rows])),
        "mean_collisions": float(np.mean([r["collisions"] for r in rows])),
        "mean_steps": float(np.mean([r["steps"] for r in rows])),
        "mean_min_distance": float(np.mean([r["min_distance"] for r in rows])),
    }
    print(f"[ref-eval] summary {summary}", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()

    ensure_dir(C.LOG_DIR)
    with open(os.path.join(C.LOG_DIR, "eval_reference.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    env.close()


def smoke(env):
    steps = int(os.environ.get("NAV_SMOKE_STEPS", "100"))
    fixed_action = os.environ.get("NAV_SMOKE_ACTION", "").strip().lower()
    rng = np.random.default_rng(C.SEED)

    obs = env.reset()
    print(
        f"[smoke] obs_shape={obs.shape} obs_dim={env.obs_dim} "
        f"obs_range=({obs.min():.3f},{obs.max():.3f}) "
        f"phero_total={env.pheromone.total():.2f} collision=geometry",
        flush=True,
    )
    if env.obs_dim > 11:
        print(f"[smoke] obs0_extra={np.round(obs[0, 11:], 3)}", flush=True)

    if fixed_action == "park":
        # 把 5 台车放到目标点附近，验证连续 3 步后是否锁存停车
        spots = [
            (0.00, 0.86),
            (0.08, 0.84),
            (-0.08, 0.84),
            (0.04, 0.92),
            (-0.04, 0.92),
        ]
        for i, (x, y) in enumerate(spots):
            env.robots[i].getField("translation").setSFVec3f([x, y, 0.0])
            env.robots[i].getField("rotation").setSFRotation([0.0, 0.0, 1.0, 0.0])
            env.robots[i].resetPhysics()

    if fixed_action == "collide":
        # robot0 正对 wall0 撞墙；robot1 从 (0, 0.7) 向 +y 撞场地边界
        wall_pos = env.walls[0].getPosition()
        env.robots[0].getField("translation").setSFVec3f(
            [wall_pos[0], wall_pos[1] - 0.12, 0.0]
        )
        env.robots[1].getField("translation").setSFVec3f([0.0, 0.70, 0.0])
        for i in (0, 1):
            env.robots[i].getField("rotation").setSFRotation([0.0, 0.0, 1.0, np.pi / 2])
            env.robots[i].resetPhysics()
        for i in range(2, C.NUM_ROBOTS):
            env.robots[i].getField("translation").setSFVec3f([-0.8, -0.8, 0.0])
            env.robots[i].resetPhysics()

    for t in range(steps):
        if fixed_action == "forward":
            actions = np.full((C.NUM_ROBOTS, C.ACTION_DIM), 0.8, dtype=np.float32)
        elif fixed_action == "spin":
            actions = np.tile(np.array([[0.8, -0.8]], dtype=np.float32), (C.NUM_ROBOTS, 1))
        elif fixed_action == "collide":
            actions = np.zeros((C.NUM_ROBOTS, C.ACTION_DIM), dtype=np.float32)
            actions[0] = [0.8, 0.8]
            actions[1] = [0.8, 0.8]
        elif fixed_action == "park":
            actions = np.zeros((C.NUM_ROBOTS, C.ACTION_DIM), dtype=np.float32)
        else:
            actions = rng.uniform(-1.0, 1.0, size=(C.NUM_ROBOTS, C.ACTION_DIM)).astype(np.float32)

        obs, rewards, done, info = env.step(actions)
        if t % 10 == 0 or fixed_action == "park":
            print(
                f"[smoke] t={t} dist={np.round(info['distances'], 3)} "
                f"geo={np.round(info.get('geodesic_distances', []), 3)} "
                f"reward={np.round(rewards, 3)} "
                f"sonar_max={np.round(env.sonar.max(axis=1), 0)} "
                f"collision={env.last_collision_flags} coll={info['collisions']} "
                f"parked={info['parked'].astype(int)} stuck={info['stuck'].astype(int)} "
                f"phero_total={env.pheromone.total():.2f} "
                f"trail={int(env.success_trail_exists)} "
                f"first_succ={info['first_success_step']} "
                f"stuck_events={info['stuck_events']}",
                flush=True,
            )
        if done:
            print(
                f"[smoke] done t={t} success={info['success']} "
                f"coll={info['collisions']} phero_total={env.pheromone.total():.2f}",
                flush=True,
            )
            obs = env.reset()

    print("[smoke] OK", flush=True)
    env.close()


def main():
    mode = os.environ.get("NAV_MODE", "train").strip().lower()
    env = None
    try:
        env = EpuckEnv()
        print(
            f"[env] python={sys.executable} timestep={env.timestep} "
            f"robots={len(env.robots)} walls={len(env.walls)} mode={mode}",
            flush=True,
        )
        if mode == "smoke":
            smoke(env)
        elif mode == "eval":
            run_eval(env)
        elif mode in ("diagnose", "diag"):
            run_diagnose(env)
        elif mode in ("train_mappo", "mappo"):
            train_mappo(env)
        elif mode in ("eval_ref", "eval_reference"):
            run_reference_eval(env)
        else:
            train(env)
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        if env is not None:
            env.close(1)
        raise


if __name__ == "__main__":
    main()
