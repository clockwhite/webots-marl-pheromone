import os

import numpy as np


def normalize_to_range(value, min_val, max_val, new_min, new_max, clip=False):
    """把 value 从 [min_val, max_val] 线性映射到 [new_min, new_max]。"""
    value = float(value)
    ratio = (new_max - new_min) / (max_val - min_val)
    result = ratio * (value - max_val) + new_max
    if clip:
        result = np.clip(result, min(new_min, new_max), max(new_min, new_max))
    return float(result)


def wrap_to_pi(angle):
    """把角度折到 (-pi, pi]。"""
    return (float(angle) + np.pi) % (2.0 * np.pi) - np.pi


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
