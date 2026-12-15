# 代码审查记录（2026-12-15）

范围：`nav_rl_project`（我们的实现）与 `nav_task-main`（参考仓）。
方式：`code-review` 审查 + 人工核对；共 19 条，其中我们 7 条（已修）、参考仓 12 条（未改，仅记录）。

---

## 1. 我们的代码（7 条，全部已修）

| # | 位置 | 问题 | 修复 |
|---|---|---|---|
| 1 | `supervisor_manager.py:400` | 车位停止只看距车位 <0.02 m；外侧车位距目标 0.1726 m，最远可停在 0.1926 m > 0.18；已分配车位的车又被脱困/最后接近跳过，全队到达永远不成立（4/5 停在 0.187–0.201 的直接原因） | 停止条件改为“距车位 <0.015 m **且** 距目标 <0.18 m”；不满足就继续朝车位走 |
| 2 | `supervisor_manager.py:181` | reset 在 supervisor.step 之后 `_flush_receivers()`，把本局新传感器包清空；`_read_obs` 沿用上一局旧声呐（首局为 0） | 先清 `self.sonar`、flush 旧包，再 step，最后 `_read_obs` 读新包 |
| 3 | `supervisor_manager.py:233` | 出生避墙只按墙中心 <0.15 m；墙长 0.4 m 且有旋转，墙端附近可生在墙内；fallback 不检查 | 用墙矩形（含 wall4 旋转）+ 机器人半径 + 0.015 m 余量；fallback 取 300 次中最好的候选 |
| 4 | `config.py:85/92/102` | 前方声呐阈值 raw 1500/1000/2000，对应约 1 cm/0.6 cm，转向/停车太晚 | 改为 300/250/400（约 2.5/2.8/1.9 cm） |
| 5 | `supervisor_manager.py:996` | `run_reference_eval` 未关闭默认规则层（PARK_SLOTS=1 等），参考对比被覆盖 | 函数内强制关闭 `RECOVERY/FINAL_APPROACH/PARK_SLOTS/PARK_ON_ARRIVAL` |
| 6 | `config.py:32` | `BINARIZE_SONAR` 把 0.6 作用在 sonar/4095 上（raw≈2457），参考仓的 0.6 是作用在 0..1023 上（raw≈818） | 改为参考公式：0..1023→[-1,1] 再按 0.6 二值化 ±1 |
| 7 | `supervisor_manager.py:594` | `REFERENCE_OBS` 的 dy 写成 `(0.9-y)/0.97`，参考是 `0.9 - y/0.97`，恒定偏移约 0.0278 | REFERENCE_OBS 分支按参考公式计算 dx/dy |

修复没有重训模型。修复后 10 局（`logs/p1_fixed_eval/`）：

| 指标 | 修复前（slots） | 修复后（slots） |
|---|---|---|
| success | 20% | 20% |
| arrived | 76% | 76% |
| collisions | 14.7 | **13.4** |
| steps | 937 | **935** |
| score | 0.317 | 0.317 |

结论：这些是真实缺陷，修复后碰撞/步数略好，0.187–0.201 的车位外停车现象消失；但 success 没有跳升，因为剩下的失败是 **0.213–1.3 m 的远掉队**，不是车位停止条件。

### 后续实验记录

- **车位优化（4 上 + 1 下）**：前 4 台到达车停上方 4 个车位，第 5 台自动拿下方车位 `(0,0.75)`，从下方直接进场。10 局：success 30%、arrived 80%、collisions 14.0、steps 905、score 0.339（`logs/p1_slots2_eval/`）。剩余 4/5 的最后一台在 0.76–1.27 m。
- **连续场跟随（失败，已回退）**：把脱困阶段 2 改为连续沿 ascent 直到到达，10 局 success 10%/arrived 50%/collisions 16.4/score 0.212，recovery 72 次；日志 `logs/p1_continuous_eval/`，代码保留 150 步占空比版。
- **P3 训练（进行中）**：`REWARD_TEAM_WORST_SCALE=3.0` + `ALPHA_MIN=0.01` + 4 上 1 下车位 + 三个规则层，300k 步（`logs/p3/`、`models/p3/`）；完成后 10 局评估，仍 4/5 则上 MAPPO。

修复后参考仓重测（`logs/ref_fixed_eval/`）：20% / 76% / 52.1 / 889 / 0.326（修复前观测/flags 为 20% / 68% / 61.5 / 886 / 0.295）。参考仓自己的代码 bug 仍在，这个数字只是用我们修正后的观测约定得到的结果。

---

## 2. 参考仓（12 条 pre-existing，未改）

| # | 位置 | 问题 | 影响 |
|---|---|---|---|
| 1 | `juji.../supervisor_manager.py:171` | `px/py = 0.0016*(choice(500,5)-500)` → 全在 [-0.8,0)；5 台车只出生在左下象限 | 初始分布严重偏置；`sac_mid` 是在此分布上训练的 |
| 2 | `:144` | `obs_history` reset 不清空；reward 用 `obs_history[steps-2]` | 第 2 局起取到上一局旧观测；3e6 步列表撑到 GB 级 |
| 3 | `:119` | 任一机器人丢包就把整个 `ds_value` 清零 | 其他已解析机器人的声呐也变成 -1（无遮挡） |
| 4 | `sac_rl.py:233` | `evaluate_policy` 在每台机器人的 for 循环里调用 `env.step(a)` | 一轮推进 5 个仿真步；`np.empty` 未赋值元素被发送；评估完全失真 |
| 5 | `supervisor_manager.py:227` | `evaluate_freq=1`、`random_steps=0` | 每训练 1 步评估 3 局，叠加 #4 每步约 15000 环境步，3e6 无法完成 |
| 6 | `:265` / `:205-206` | 只创建 `sac_all_map`、`exports_sac_all_map`，但保存到 `data_train/`；目录不存在 | 首次保存即 `FileNotFoundError`；`sac_all_map` 与 `sac_mid` 路径也不一致 |
| 7 | `sac_rl.py:239` / `:131` | `agent.save_models()` 被注释；`SAC.load_model=True` 写死 | 训练不保存新模型；仓库里的 `sac_mid` 只是加载的检查点，没有步数/成绩记录 |
| 8 | `nav_task-main/controllers/.../supervisor_manager.py:215` | 根目录模板 `__main__` 有一段未缩进中文 → `IndentationError`；根目录缺 `sac_rl.py`/models 源码 | 根目录模板不可运行；完整实现在 `juji-chanjing - dongtai/` |
| 9 | `juji.../supervisor_manager.py:168` | reset 用 `simulationReset()`/`simulationResetPhysics()`；robot_controller 只在 init enable receiver | 实测 reset 后 receiver 状态被重置、机器人收不到动作；我们改用手动 reset |
| 10 | `:116` | 声呐按 0..1023 归一化，实际量程 0..4095 | 读数大量 clip；二值化阈值语义错误（0.6 对应 raw≈818 而非 2457） |
| 11 | `:127` | 朝向 0..2π，但 `observation_space` Box 是 [-1,1] | 尺度/元数据不一致 |
| 12 | `sac_rl.py:1` | 依赖 gym、wandb、tensorboard 和未使用的 DDPG，仓库没有依赖清单 | 当前环境直接 import 失败 |

参考仓的 `sac_mid` 只在 `models/saved/sac_mid/` 下，没有训练步数/曲线/结果文件；`a_pyecharts.pyc` 是商场销售额示例，与训练无关。

---

## 3. 墙与停车（用户问题）

- **墙**：每局 `_randomize_walls` 随机 x（每面墙 3 个候选），y 固定、旋转固定；局内墙静止。参考仓完全一样。不是只有车随机，但墙是一维有限随机；需要更多样性可再随机 y/旋转，信息素场会按实际墙位重建自由格子。
- **停车**：动作 `[0,0]` 就是左右轮速度 0；Policy 可以输出 0；上方车位在车位内下发 `[0,0]`；到达 0.18 m 内有 0.6/步的到达/停留奖励。脱困层只对“未到达 + 100 步无进展 + 有成功轨迹”的车强制动。修复前的问题正是车位让车停在 0.18 m 外；修复后已要求同时在 0.18 m 内。
