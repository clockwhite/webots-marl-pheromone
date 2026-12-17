"""把 diagnose JSONL 画成逐局轨迹图和失败特征图。

用法：
    python tools/plot_diagnose.py --p1 logs/diag_p1_30.jsonl --p5 logs/diag_p5_30.jsonl
输出：
    logs/diag_p1_trajectories.png
    logs/diag_p5_trajectories.png
    logs/diag_failure_features.png
"""

import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "controllers", "supervisor_manager"))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from analyze_diagnose import episode_geometry, failed_car_rows  # noqa: E402

GOAL = np.array([0.0, 0.9])


def load(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def wall_polygon(w):
    wx, wy, yaw, hx, hy = w
    c, s = np.cos(yaw), np.sin(yaw)
    corners = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]])
    rot = np.array([[c, -s], [s, c]])
    return corners @ rot.T + np.array([wx, wy])


def plot_episodes(rows, out_path, title):
    n = len(rows)
    cols = 6
    rws = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rws, cols, figsize=(cols * 2.6, rws * 2.6))
    axes = np.array(axes).reshape(-1)
    for ax in axes:
        ax.axis("off")
    for ax, r in zip(axes, rows):
        ax.set_xlim(-1.02, 1.02)
        ax.set_ylim(-1.02, 1.02)
        ax.set_aspect("equal")
        ax.add_patch(
            plt.Rectangle((-1, -1), 2, 2, fill=False, edgecolor="black", lw=1.2)
        )
        for w in r["walls"]:
            ax.add_patch(
                Polygon(wall_polygon(w), closed=True, facecolor="0.25", edgecolor="none")
            )
        ax.scatter([GOAL[0]], [GOAL[1]], marker="*", s=70, color="gold", edgecolor="k", zorder=5)
        spawn = np.asarray(r["spawn"], dtype=float)
        for i in range(5):
            tr = np.asarray(r["trajectories"][i], dtype=float)
            color = "#1f77b4" if r["arrived"][i] else "#d62728"
            lw = 1.0 if r["arrived"][i] else 1.8
            if len(tr) >= 2:
                ax.plot(tr[:, 0], tr[:, 1], color=color, lw=lw, alpha=0.8)
            ax.scatter([spawn[i, 0]], [spawn[i, 1]], s=10, color=color, edgecolor="none", zorder=4)
            if not r["arrived"][i]:
                ax.scatter(
                    [tr[-1, 0]], [tr[-1, 1]], s=28, marker="x", color=color, zorder=6
                )
        ax.set_title(
            f"ep{r['episode']} {'OK' if r['success'] else 'FAIL'} arr={int(np.sum(r['arrived']))} "
            f"t={r['steps']} c={r['collisions']}",
            fontsize=7,
            pad=2,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.axis("on")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print("saved", out_path)


def feature_figure(rows_dict, out_path):
    names = list(rows_dict.keys())
    colors = {"P1.3": "#1f77b4", "P5": "#ff7f0e"}
    geoms = {}
    failed = {}
    for name in names:
        rows = rows_dict[name]
        geoms[name] = episode_geometry(rows)
        failed[name] = failed_car_rows(rows, geoms[name])

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))

    # (1) failed final positions + goal
    ax = axes[0, 0]
    for name in names:
        fc = failed[name]
        if fc:
            xy = np.array([x["final_pos"] for x in fc])
            ax.scatter(
                xy[:, 0], xy[:, 1], s=35, alpha=0.7,
                label=f"{name} failed ({len(fc)})", color=colors.get(name),
            )
        else:
            ax.scatter([], [], label=f"{name} failed (0)", color=colors.get(name))
    ax.scatter([GOAL[0]], [GOAL[1]], marker="*", s=180, color="gold", edgecolor="k", zorder=5)
    ax.set_xlim(-1.02, 1.02)
    ax.set_ylim(-1.02, 1.02)
    ax.set_aspect("equal")
    ax.add_patch(plt.Rectangle((-1, -1), 2, 2, fill=False, edgecolor="k"))
    ax.set_title("failed cars: final positions")
    ax.legend(fontsize=8)

    # (2) final distance distribution of failed cars
    ax = axes[0, 1]
    bins = np.linspace(0.18, 1.8, 18)
    for name in names:
        vals = [x["final_dist"] for x in failed[name]]
        if vals:
            ax.hist(vals, bins=bins, alpha=0.55, label=name, color=colors.get(name))
    ax.set_xlabel("final distance to goal (m)")
    ax.set_ylabel("failed car count")
    ax.set_title("failed cars: final distance")
    ax.legend(fontsize=8)

    # (3) min distance ever distribution of failed cars
    ax = axes[0, 2]
    for name in names:
        vals = [x["min_dist"] for x in failed[name]]
        if vals:
            ax.hist(vals, bins=bins, alpha=0.55, label=name, color=colors.get(name))
    ax.set_xlabel("min distance ever to goal (m)")
    ax.set_ylabel("failed car count")
    ax.set_title("failed cars: closest approach")
    ax.legend(fontsize=8)

    # (4) failure rate by start distance rank (0=farthest at spawn)
    ax = axes[1, 0]
    width = 0.35
    ranks = np.arange(5)
    for k, name in enumerate(names):
        rows = rows_dict[name]
        total = np.zeros(5)
        fail = np.zeros(5)
        for r in rows:
            spawn = np.asarray(r["spawn"], dtype=float)
            sd = np.linalg.norm(spawn - GOAL, axis=1)
            order = np.argsort(-sd)
            rank = np.empty(5, dtype=int)
            rank[order] = np.arange(5)
            for i in range(5):
                total[rank[i]] += 1
                if not r["arrived"][i]:
                    fail[rank[i]] += 1
        rate = fail / np.maximum(total, 1)
        ax.bar(ranks + (k - 0.5) * width, rate, width=width, label=name, color=colors.get(name), alpha=0.8)
    ax.set_xticks(ranks)
    ax.set_xlabel("start-distance rank (0 = farthest from goal)")
    ax.set_ylabel("failure rate")
    ax.set_title("failure rate by spawn rank")
    ax.legend(fontsize=8)

    # (5) failure rate by number of walls on straight spawn->goal line
    ax = axes[1, 1]
    for k, name in enumerate(names):
        rows = rows_dict[name]
        g = geoms[name]
        total = np.zeros(4)
        fail = np.zeros(4)
        for r in rows:
            for i in range(5):
                h = min(int(g[r["episode"]]["start_hits"][i]), 3)
                total[h] += 1
                if not r["arrived"][i]:
                    fail[h] += 1
        rate = fail / np.maximum(total, 1)
        ax.bar(np.arange(4) + (k - 0.5) * width, rate, width=width, label=name, color=colors.get(name), alpha=0.8)
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(["0", "1", "2", ">=3"])
    ax.set_xlabel("walls crossed by straight spawn->goal line")
    ax.set_ylabel("failure rate")
    ax.set_title("failure rate by straight-line wall crossings")
    ax.legend(fontsize=8)

    # (6) failure rate by start detour ratio
    ax = axes[1, 2]
    bins = [1.0, 1.05, 1.10, 1.15, 1.20, 1.25, 1.30, 2.0]
    for k, name in enumerate(names):
        rows = rows_dict[name]
        g = geoms[name]
        total = np.zeros(len(bins) - 1)
        fail = np.zeros(len(bins) - 1)
        for r in rows:
            for i in range(5):
                d = g[r["episode"]]["start_detour"][i]
                b = int(np.clip(np.digitize(d, bins) - 1, 0, len(total) - 1))
                total[b] += 1
                if not r["arrived"][i]:
                    fail[b] += 1
        rate = np.where(total > 0, fail / np.maximum(total, 1), 0)
        ax.plot(np.arange(len(rate)), rate, marker="o", label=name, color=colors.get(name))
    ax.set_xticks(np.arange(len(bins) - 1))
    ax.set_xticklabels([f"{bins[i]:.2f}-{bins[i+1]:.2f}" for i in range(len(bins) - 1)], rotation=45, fontsize=7)
    ax.set_xlabel("start geodesic detour ratio (d_geo / d_euclid)")
    ax.set_ylabel("failure rate")
    ax.set_title("failure rate by start detour ratio")
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print("saved", out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--p1", default="logs/diag_p1_30.jsonl")
    parser.add_argument("--p5", default="logs/diag_p5_30.jsonl")
    args = parser.parse_args()
    paths = {"P1.3": args.p1, "P5": args.p5}
    rows_dict = {}
    for name, p in paths.items():
        p = p if os.path.isabs(p) else os.path.join(ROOT, p)
        if not os.path.exists(p):
            print("missing", p)
            continue
        rows = load(p)
        rows_dict[name] = rows
        if name == "P1.3":
            out = os.path.join(ROOT, "logs", "diag_p1_trajectories.png")
        else:
            out = os.path.join(ROOT, "logs", f"diag_{name.lower()}_trajectories.png")
        plot_episodes(rows, out, f"{name}: trajectories (blue=arrived, red=failed, x=failed final)")
    if len(rows_dict) >= 2:
        feature_figure(rows_dict, os.path.join(ROOT, "logs", "diag_failure_features.png"))


if __name__ == "__main__":
    main()
