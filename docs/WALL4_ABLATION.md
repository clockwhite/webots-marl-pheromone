# 右下角斜墙 wall4 消融实验（P5 best + P7 规则，30 局配对）

- 日期：2026-12-17
- 模型/规则：`models/p5/best.pt`，`NAV_GEODESIC=1`，P7 规则层默认开启（自适应最后接近 + 车位两段式进位/被挡重试）
- 对照：`NAV_WALL4_MODE=normal`（原始 30° 斜墙）/ `flat`（同位置压平为 yaw=0 的水平墙）/ `remove`（移到场地外，等效删除）
- 测试方式：`NAV_MODE=diagnose`，每臂 30 局；通过 `NAV_EPISODE_SCRIPT` 固定同一套墙位和同一套出生点
- 原始数据：`logs/diag_p5_abl_{normal,flat,remove}_30.jsonl`；
  脚本：`logs/ablation_episodes_30.jsonl`；汇总：`logs/diag_wall4_ablation_analysis.txt`

## 1. 实验设计说明

`wall4` 是原始 `其他资源/empty.wbt` 中唯一带旋转的墙（`rotation 0 0 -1 -0.523595`，即 yaw=+30°），
位置在右下角 `y=-0.69`，x 在 `[0.255, 0.355, 0.455]` 内随机。

第一次直接跑三种模式时发现：不同墙型会改变 `_sample_spawn_positions` 的拒绝次数，
使 `env.rng` 后续流分叉——从某局开始连墙的 x 选择都不同，不是公平对照（那次“flat 大幅变差”是不同随机局造成的，已废弃）。

因此加入：
- `NAV_WALL4_MODE`：只在 `reset` 后修改 `walls[4]`（`flat` 设旋转为恒等；`remove` 平移到 `(5,5)`；`normal` 不改）；
- `NAV_EPISODE_SCRIPT`：从 JSONL 读取每局固定墙位和出生点，三种模式使用完全相同的环境；
- `tools/make_ablation_script.py`：用独立 RNG 生成出生点，并让出生点同时避开 normal/flat/remove 三种墙型。

已验证：三臂 30/30 局除 wall4 外的 6 面墙完全相同、30/30 局出生点完全相同。
另外，用脚本模式回放原始 `logs/diag_p5_p7_30.jsonl` 的出生点，前 3 局结果与原始运行逐字段一致（步数/到达数/碰撞数相同），确认脚本模式本身无额外影响。

> 注意：这批配对脚本的出生点比之前无脚本的 seed-0 30 局更难（script normal 为 30%/68%，之前 P5+P7 seed-0 为 63%/87%），
> 说明该多智能体任务对出生点抽样和“首车到达→信息素脱困”的级联很敏感。
> **消融只能在同一批脚本内横向比较 normal/flat/remove 的相对变化，绝对值不要与之前不同批次的 30 局混比。**

## 2. 结果（30 局配对，同一墙位/出生点）

| 模式 | success（5 台全到） | arrived | collisions/局 | steps | 代理 score |
|---|---|---|---|---|---|
| normal（原始斜墙） | 30.0%（9/30） | 68.0% | 11.13 | 942.6 | 0.283 |
| **flat（压平）** | 30.0%（9/30） | 68.0% | **7.17** | 928.3 | 0.286 |
| **remove（删除）** | **33.3%（10/30）** | **69.3%** | **7.53** | **922.9** | **0.293** |

### 2.1 配对差值

| 对比 | collisions 平均差 | collisions 中位数差 | 碰撞更低/相同/更高局数 | steps 平均差 | success 变化 | arrived 变化 |
|---|---|---|---|---|---|---|
| normal → flat | **-3.97/局** | -2.0 | 17 / 6 / 7 | -14.3 | 9/30 → 9/30（互换 2 局） | 68.0% → 68.0% |
| normal → remove | **-3.60/局** | 0.0 | 14 / 4 / 12 | -19.7 | 9/30 → 10/30（+1 局） | 68.0% → 69.3%（+1.3pp） |

- flat：normal-only 成功局 `[17, 22]`，flat-only 成功局 `[18, 25]`；大部分局的到达车数不变（24/30 局相同），
  碰撞下降较一致（17 局更低），说明压平主要减少的是撞墙/被斜墙卡住造成的碰撞。
- remove：normal-only 成功局 `[22]`，remove-only 成功局 `[9, 18]`；碰撞均值的下降主要来自几局高碰撞局
  （ep18: 26→0，ep19: 59→4，ep26: 28→7），但也有少数局变差（ep7: 7→21，ep23: 9→12），
  中位数差为 0，单看 30 局波动较大。
- 失败车总数：normal 48 辆 → flat 48 辆 → remove 46 辆；失败分类（最终距离）：
  - normal：<0.30 m 6 辆 / 0.30–0.60 m 8 辆 / >=0.60 m 34 辆；
  - flat：3 / 11 / 34；
  - remove：9 / 7 / 30。
  三种模式下远掉队（>=0.60 m）都仍占主体（30–34 辆）。

## 3. 结论

1. **右下角斜墙 wall4 主要是碰撞来源，而不是“完不成”的主因**：
   压平/删除后平均碰撞从 11.1 降到 7.2–7.5（约减少 1/3），但 success 只有 0~+1 局变化，arrived 0~+1.3pp 变化，
   都在 30 局抽样波动范围内。
2. **压平与删除的效果接近**：两者都能拿到大部分碰撞收益；删除对 success/arrived/steps 略好一点（+1 局、-20 步），
   但碰撞均值的优势主要来自少数高碰撞局，flat 的碰撞下降更稳定。若不想改动原始场地（保留右下角有墙），
   把 wall4 压平就能拿到主要收益。
3. **远距离掉队仍是主要失败模式**（三种模式都 30+ 辆最终 >=0.60 m），
   与之前的分析一致：瓶颈在墙端绕行/脱困和无首车到达时信息素脱困不触发，而不是这一面单独的墙。

## 4. 复现命令

```bash
cd nav_rl_project
WEBOTS="/c/Program Files/Webots/msys64/mingw64/bin/webots.exe"

# 1) 由已有 normal 30 局墙位生成配对脚本（出生点同时避开三种墙型）
python tools/make_ablation_script.py logs/diag_p5_p7_30.jsonl logs/ablation_episodes_30.jsonl

# 2) 三臂各跑 30 局
for MODE in normal flat remove; do
  NAV_MODE=diagnose NAV_MODEL_PATH=models/p5/best.pt NAV_EVAL_EPISODES=30 \
    NAV_GEODESIC=1 NAV_WALL4_MODE=$MODE \
    NAV_EPISODE_SCRIPT=logs/ablation_episodes_30.jsonl \
    NAV_DIAG_PATH=logs/diag_p5_abl_${MODE}_30.jsonl \
    "$WEBOTS" --batch --mode=fast --no-rendering --stdout --stderr worlds/empty.wbt
done

# 3) 汇总
python tools/analyze_diagnose.py \
  logs/diag_p5_abl_normal_30.jsonl \
  logs/diag_p5_abl_flat_30.jsonl \
  logs/diag_p5_abl_remove_30.jsonl
```
