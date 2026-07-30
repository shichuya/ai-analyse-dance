"""镜像翻转处理：解决老师面对镜头 vs 学员面对镜头的左右反转问题。"""

from __future__ import annotations

import numpy as np


def mirror_keypoints(keypoints: np.ndarray, frame_width: float) -> np.ndarray:
    """水平镜像翻转关键点坐标，同时交换左右对称点。

    keypoints: (T, 133, 2)
    frame_width: 视频宽度像素
    返回翻转后的 (T, 133, 2)。
    """
    kpts = keypoints.copy()

    # 1. X 坐标镜像
    kpts[:, :, 0] = frame_width - kpts[:, :, 0]

    # 2. 交换左右对称关键点
    for left_idx, right_idx in _SYMMETRIC_PAIRS:
        kpts[:, [left_idx, right_idx]] = kpts[:, [right_idx, left_idx]]

    return kpts


# COCO-WholeBody 133 点的左右对称索引对
_SYMMETRIC_PAIRS = [
    # 身体（COCO 17 点）
    (1, 2),    # 左眼 - 右眼
    (3, 4),    # 左耳 - 右耳
    (5, 6),    # 左肩 - 右肩
    (7, 8),    # 左肘 - 右肘
    (9, 10),   # 左腕 - 右腕
    (11, 12),  # 左髋 - 右髋
    (13, 14),  # 左膝 - 右膝
    (15, 16),  # 左踝 - 右踝
    # 双脚
    (17, 20),  # 左脚尖 - 右脚尖
    (18, 21),  # 左脚内 - 右脚内
    (19, 22),  # 左脚跟 - 右脚跟
    # 左手(91-111) vs 右手(112-132)
    *[(91 + i, 112 + i) for i in range(21)],
]


def auto_detect_mirror(
    ref_kpts: np.ndarray, stu_kpts: np.ndarray, frame_width: float
) -> tuple[bool, np.ndarray]:
    """自动检测学员视频是否需要镜像翻转。

    比较原始方向和镜像方向的躯干匹配误差，选误差小的。
    返回 (是否翻转了, 处理后的学员关键点)。
    """
    from .comparison import _normalize_skeleton

    ref_norm = _normalize_skeleton(ref_kpts[:30])  # 只看前 30 帧快速判断
    stu_norm = _normalize_skeleton(stu_kpts[:30])
    stu_mirror_norm = _normalize_skeleton(mirror_keypoints(stu_kpts[:30], frame_width))

    # 计算躯干 + 四肢端点的距离
    check_indices = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
    err_normal = np.linalg.norm(
        ref_norm[:, check_indices] - stu_norm[:, check_indices], axis=-1
    ).mean()
    err_mirror = np.linalg.norm(
        ref_norm[:, check_indices] - stu_mirror_norm[:, check_indices], axis=-1
    ).mean()

    if err_mirror < err_normal * 0.85:  # 镜像明显更好
        return True, mirror_keypoints(stu_kpts, frame_width)
    return False, stu_kpts
