# logs 目录说明

- `logs/p1/`：P1（长程信息素扩散场 + 22 维观测）的训练日志、评估日志、曲线。
- `logs/p0/`：P0（网格信息素）的日志/曲线/模型，保留用于对比。
- `runs/500k_baseline/`：500k 基线（11 维观测）的日志、曲线和 checkpoint。
- 正式训练前请确保 `logs/p1/` 为空；训练会自动创建 `train_log.csv`、`eval_log.csv`。
- 训练后画图：`python tools/plot_training.py --log-dir logs/p1`

- `logs/p1_fixed_eval/`：代码审查修复后的 10 局评估（20%/76%/13.4/935/0.317）。
- `logs/ref_fixed_eval/`：修复后参考 actor 重测（20%/76%/52.1/889/0.326）。
