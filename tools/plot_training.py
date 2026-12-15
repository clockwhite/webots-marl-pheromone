"""把 logs/*.csv 画成训练曲线（小多图，避免双 y 轴）。

用法：
    python tools/plot_training.py --log-dir logs/p0
输出：
    <log-dir>/training_curves.png
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _resolve_log_dir(value):
    return value if os.path.isabs(value) else os.path.join(ROOT, value)


parser = argparse.ArgumentParser()
parser.add_argument("--log-dir", default=os.path.join("logs", "p0"))
ARGS = parser.parse_args()
LOG_DIR = _resolve_log_dir(ARGS.log_dir)
OUT = os.path.join(LOG_DIR, "training_curves.png")

# 校验过的分类色（dataviz 参考调色板 slot 1 / 2），以及图表 chrome
BLUE = "#257de0"
ORANGE = "#f47230"
BLUE_LIGHT = "#9dc8f7"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
SURFACE = "#ffffff"


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=8)
    ax.set_xlabel(xlabel, fontsize=9, color=INK_2)
    ax.set_ylabel(ylabel, fontsize=9, color=INK_2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#c2c2c2")
    ax.tick_params(colors=INK_2, labelsize=8)


def _rolling(series, window):
    window = max(1, min(window, len(series)))
    return series.rolling(window, min_periods=1).mean()


def main():
    train_path = os.path.join(LOG_DIR, "train_log.csv")
    eval_path = os.path.join(LOG_DIR, "eval_log.csv")
    if not os.path.exists(train_path) and not os.path.exists(eval_path):
        raise SystemExit("logs/ 下还没有 train_log.csv 或 eval_log.csv，先跑一次训练。")

    train = pd.read_csv(train_path) if os.path.exists(train_path) else None
    evals = pd.read_csv(eval_path) if os.path.exists(eval_path) else None

    fig, axes = plt.subplots(3, 2, figsize=(12, 10), facecolor=SURFACE)
    axes = axes.flatten()

    # 1. 训练回报（原始 + 滑动平均，同色系深浅）
    ax = axes[0]
    if train is not None and not train.empty:
        x = train["total_steps"]
        ax.plot(x, train["return_mean"], color=BLUE_LIGHT, linewidth=1.0, marker="o", markersize=2.5, label="raw")
        ax.plot(x, _rolling(train["return_mean"], 20), color=BLUE, linewidth=2.0, marker="o", markersize=3.0, label="20-episode mean")
        ax.legend(frameon=False, fontsize=8, labelcolor=INK_2)
    _style(ax, "Training return", "environment steps", "mean agent return")

    # 2. 评估：成功率 vs 到达比例
    ax = axes[1]
    if evals is not None and not evals.empty:
        x = evals["total_steps"]
        ax.plot(x, evals["success_rate"], color=BLUE, linewidth=2.0, marker="o", markersize=4, label="success rate")
        ax.plot(x, evals["arrived_frac"], color=ORANGE, linewidth=2.0, marker="o", markersize=4, label="arrived fraction")
        ax.set_ylim(-0.02, 1.02)
        ax.legend(frameon=False, fontsize=8, labelcolor=INK_2)
    _style(ax, "Evaluation: arrival", "environment steps", "fraction")

    # 3. 评估代理分数
    ax = axes[2]
    if evals is not None and not evals.empty:
        ax.plot(evals["total_steps"], evals["score"], color=BLUE, linewidth=2.0, marker="o", markersize=4)
        ax.set_ylim(-0.02, 1.02)
    _style(ax, "Evaluation: proxy score", "environment steps", "score")

    # 4. 每局碰撞事件数
    ax = axes[3]
    if train is not None and not train.empty:
        ax.plot(train["total_steps"], train["collisions"], color=BLUE_LIGHT, linewidth=1.0, marker="o", markersize=2.5, label="raw")
        ax.plot(train["total_steps"], _rolling(train["collisions"], 20), color=BLUE, linewidth=2.0, marker="o", markersize=3.0, label="20-episode mean")
        ax.legend(frameon=False, fontsize=8, labelcolor=INK_2)
    _style(ax, "Collisions per episode", "environment steps", "count")

    # 5. 温度系数 alpha
    ax = axes[4]
    if train is not None and not train.empty and "alpha" in train:
        alpha = pd.to_numeric(train["alpha"], errors="coerce")
        ax.plot(train["total_steps"], alpha, color=BLUE, linewidth=2.0, marker="o", markersize=3.0)
    _style(ax, "SAC temperature alpha", "environment steps", "alpha")

    # 6. 损失
    ax = axes[5]
    if train is not None and not train.empty:
        actor_col = train.get("actor_loss")
        actor = pd.to_numeric(actor_col, errors="coerce") if actor_col is not None else None
        critic_col = train.get("critic_loss")
        critic_label = "critic loss"
        if critic_col is None:
            critic_col = train.get("value_loss")
            critic_label = "value loss"
        critic = pd.to_numeric(critic_col, errors="coerce") if critic_col is not None else None
        if actor is not None and actor.notna().any():
            ax.plot(train["total_steps"], actor, color=BLUE, linewidth=1.5, marker="o", markersize=3.0, label="actor loss")
        if critic is not None and critic.notna().any():
            ax.plot(train["total_steps"], critic, color=ORANGE, linewidth=1.5, marker="o", markersize=3.0, label=critic_label)
        if (actor is not None and actor.notna().any()) or (critic is not None and critic.notna().any()):
            ax.legend(frameon=False, fontsize=8, labelcolor=INK_2)
    _style(ax, "Actor / critic losses", "environment steps", "loss")

    fig.suptitle("Multi-agent navigation — training curves", x=0.02, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT, dpi=200, facecolor=SURFACE)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
