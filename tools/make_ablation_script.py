"""生成配对消融用的 episode 脚本（同墙位、同出生点）。

用法：
    python tools/make_ablation_script.py logs/diag_p5_p7_30.jsonl logs/ablation_episodes_30.jsonl

每个 episode 的墙位沿用输入 JSONL；出生点用独立 RNG 重新生成，
并同时避开 normal / flat / remove 三种 wall4 变体，保证三种模式完全配对。
"""

import argparse
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "controllers", "supervisor_manager"))
import config as C  # noqa: E402


def wall_clearance(point, walls):
    best = float("inf")
    for wx, wy, yaw, hx, hy in walls:
        c, s = math.cos(yaw), math.sin(yaw)
        rx = float(point[0]) - wx
        ry = float(point[1]) - wy
        lx = c * rx + s * ry
        ly = -s * rx + c * ry
        dx = max(abs(lx) - hx, 0.0)
        dy = max(abs(ly) - hy, 0.0)
        best = min(best, float(math.hypot(dx, dy)))
    return best


def all_variants(walls):
    normal = [list(w) for w in walls]
    flat = [list(w) for w in walls]
    flat[4][2] = 0.0
    remove = [list(w) for i, w in enumerate(walls) if i != 4]
    return [normal, flat, remove]


def sample_spawns(walls, rng):
    variants = all_variants(walls)
    positions = []
    min_clear = C.ROBOT_RADIUS + 0.015
    min_spacing = 0.10
    for _ in range(C.NUM_ROBOTS):
        best_candidate = None
        best_score = -float("inf")
        for _ in range(500):
            cand = rng.uniform(-0.8, 0.8, size=2)
            clearance = min(wall_clearance(cand, v) for v in variants)
            if positions:
                spacing = min(
                    float(np.linalg.norm(cand - p)) for p in positions
                )
            else:
                spacing = float("inf")
            if clearance >= min_clear and spacing >= min_spacing:
                positions.append(cand)
                break
            score = min(clearance - min_clear, spacing - min_spacing)
            if score > best_score:
                best_score = score
                best_candidate = cand
        else:
            positions.append(
                best_candidate if best_candidate is not None else rng.uniform(-0.8, 0.8, 2)
            )
    return positions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("out")
    parser.add_argument("--episodes", type=int, default=30)
    args = parser.parse_args()
    src = args.source if os.path.isabs(args.source) else os.path.join(ROOT, args.source)
    out = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    rows = [json.loads(l) for l in open(src, "r", encoding="utf-8") if l.strip()]
    rows = rows[: args.episodes]
    records = []
    for i, r in enumerate(rows):
        ep = i + 1
        rng = np.random.default_rng(20261217 + ep)
        spawn = sample_spawns(r["walls"], rng)
        records.append(
            {
                "episode": ep,
                "walls": r["walls"],
                "spawn": [list(map(float, p)) for p in spawn],
            }
        )
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    print(f"wrote {len(records)} episodes -> {out}")


if __name__ == "__main__":
    main()
