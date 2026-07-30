"""关键点序列 → 量化分析：关节角度、手指弯曲度、运动学统计。"""

from __future__ import annotations

import numpy as np
import pandas as pd

# 身体关节角度定义：名称 -> (端点A, 顶点, 端点B) 的 COCO 索引
BODY_ANGLE_DEFS = {
    "左肘": (5, 7, 9),
    "右肘": (6, 8, 10),
    "左肩": (11, 5, 7),
    "右肩": (12, 6, 8),
    "左髋": (5, 11, 13),
    "右髋": (6, 12, 14),
    "左膝": (11, 13, 15),
    "右膝": (12, 14, 16),
}

FINGER_NAMES = ["拇指", "食指", "中指", "无名指", "小指"]

# 每只手 21 点：0=腕根，之后每根手指 4 个节点（近端 -> 指尖）
_FINGER_CHAINS = [
    [0, 1, 2, 3, 4],      # 拇指
    [0, 5, 6, 7, 8],      # 食指
    [0, 9, 10, 11, 12],   # 中指
    [0, 13, 14, 15, 16],  # 无名指
    [0, 17, 18, 19, 20],  # 小指
]

HAND_OFFSETS = {"left": 91, "right": 112}


def smooth_keypoints(
    keypoints: np.ndarray,
    scores: np.ndarray,
    window: int = 5,
    min_score: float = 0.3,
) -> np.ndarray:
    """时序平滑：低置信度点置 NaN -> 线性插值补洞 -> 滑动平均。

    keypoints: (T, K, 2)，返回同形状平滑结果。
    """
    kpts = keypoints.copy()
    kpts[scores < min_score] = np.nan

    T, K, _ = kpts.shape
    flat = kpts.reshape(T, K * 2)
    df = pd.DataFrame(flat)
    df = df.interpolate(method="linear", limit_direction="both", axis=0)
    df = df.rolling(window=window, min_periods=1, center=True).mean()
    return df.to_numpy().reshape(T, K, 2)


def _angle_deg(a: np.ndarray, v: np.ndarray, b: np.ndarray) -> np.ndarray:
    """向量 v->a 与 v->b 的夹角（度），逐帧计算。a/v/b: (T, 2)"""
    u1 = a - v
    u2 = b - v
    n1 = np.linalg.norm(u1, axis=-1)
    n2 = np.linalg.norm(u2, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.sum(u1 * u2, axis=-1) / (n1 * n2)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def compute_body_angles(keypoints: np.ndarray) -> pd.DataFrame:
    """计算 8 个主要身体关节角度曲线。返回 (T, 8) DataFrame，单位：度。"""
    data = {}
    for name, (ia, iv, ib) in BODY_ANGLE_DEFS.items():
        data[name] = _angle_deg(
            keypoints[:, ia], keypoints[:, iv], keypoints[:, ib]
        )
    return pd.DataFrame(data)


def compute_finger_curls(keypoints: np.ndarray) -> dict[str, pd.DataFrame]:
    """计算左右手每根手指的弯曲度。

    弯曲度 = 沿指链各节点夹角与 180° 的平均偏差，归一化到 0~1：
    0 = 完全伸直，1 ≈ 完全握拳。
    返回 {"left": DataFrame(T, 5), "right": DataFrame(T, 5)}。
    """
    result = {}
    for side, offset in HAND_OFFSETS.items():
        hand = keypoints[:, offset : offset + 21]  # (T, 21, 2)
        data = {}
        for fname, chain in zip(FINGER_NAMES, _FINGER_CHAINS):
            bend_sum = np.zeros(hand.shape[0])
            n_joints = len(chain) - 2
            for j in range(1, len(chain) - 1):
                ang = _angle_deg(
                    hand[:, chain[j - 1]], hand[:, chain[j]], hand[:, chain[j + 1]]
                )
                bend_sum += 180.0 - ang  # 越弯，偏离 180° 越多
            curl = bend_sum / (n_joints * 180.0)
            data[fname] = np.clip(curl, 0.0, 1.0)
        result[side] = pd.DataFrame(data)
    return result


def compute_motion_stats(
    keypoints: np.ndarray, scores: np.ndarray, fps: float
) -> pd.DataFrame:
    """输出每个部位组的运动学统计：平均速度、峰值速度、检出率。"""
    from .extractor import KEYPOINT_GROUPS

    rows = []
    dt = 1.0 / fps if fps > 0 else 1.0
    for group, (lo, hi) in KEYPOINT_GROUPS.items():
        pts = keypoints[:, lo:hi]  # (T, n, 2)
        vel = np.linalg.norm(np.diff(pts, axis=0), axis=-1) / dt  # (T-1, n) 像素/秒
        detected = (scores[:, lo:hi] >= 0.3).mean()
        rows.append(
            {
                "部位": group,
                "平均速度(px/s)": float(np.nanmean(vel)),
                "峰值速度(px/s)": float(np.nanpercentile(vel, 99)),
                "检出率": float(detected),
            }
        )
    return pd.DataFrame(rows)
