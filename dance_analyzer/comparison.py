"""双视频 DTW 对比打分 + 逐部位错误标红 + 分段评分。"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .analysis import BODY_ANGLE_DEFS, HAND_OFFSETS, FINGER_NAMES, _angle_deg


# ─── DTW 对齐 ───────────────────────────────────────────────────────────────

def _normalize_skeleton(keypoints: np.ndarray) -> np.ndarray:
    """将骨骼归一化：以躯干中心为原点，肩宽为尺度。(T, 133, 2) -> (T, 133, 2)"""
    # 躯干中心 = (左肩5 + 右肩6 + 左髋11 + 右髋12) / 4
    center = keypoints[:, [5, 6, 11, 12], :].mean(axis=1, keepdims=True)  # (T, 1, 2)
    # 肩宽
    shoulder_w = np.linalg.norm(
        keypoints[:, 5] - keypoints[:, 6], axis=-1, keepdims=True
    )  # (T, 1)
    shoulder_w = np.maximum(shoulder_w, 1.0)[:, :, None]  # (T, 1, 1) 避免除0
    return (keypoints - center) / shoulder_w


def dtw_align(
    ref_kpts: np.ndarray, stu_kpts: np.ndarray
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """DTW 对齐两段归一化骨骼序列，返回 (距离矩阵, 对齐路径)。

    使用关节角度序列做 DTW（比像素坐标更鲁棒）。
    """
    from dtaidistance import dtw_ndim

    # 转为角度特征向量 (T, 8)
    ref_angles = _get_angle_features(ref_kpts)
    stu_angles = _get_angle_features(stu_kpts)

    # DTW 路径
    path = dtw_ndim.warping_path(ref_angles, stu_angles)
    return ref_angles, stu_angles, path


def _get_angle_features(kpts: np.ndarray) -> np.ndarray:
    """从 (T, 133, 2) 关键点提取 8 角度特征 (T, 8)。"""
    feats = []
    for _, (ia, iv, ib) in BODY_ANGLE_DEFS.items():
        ang = _angle_deg(kpts[:, ia], kpts[:, iv], kpts[:, ib])
        feats.append(ang)
    return np.column_stack(feats).astype(np.double)


# ─── 逐帧评分 ───────────────────────────────────────────────────────────────

# 评分用的部位分组（索引列表）
SCORING_GROUPS = {
    "左臂": [5, 7, 9],
    "右臂": [6, 8, 10],
    "左腿": [11, 13, 15],
    "右腿": [12, 14, 16],
    "躯干": [5, 6, 11, 12],
    "左手": list(range(91, 112)),
    "右手": list(range(112, 133)),
}


@dataclass
class ComparisonResult:
    """对比分析的完整结果。"""
    overall_score: float          # 0~100 总分
    frame_scores: np.ndarray      # (T_aligned,) 逐帧分数
    group_scores: dict[str, float]  # 各部位得分
    group_frame_errors: dict[str, np.ndarray]  # 各部位逐帧误差角度
    path: list[tuple[int, int]]   # DTW 对齐路径
    segment_scores: list[dict]    # 分段评分 [{start, end, score, weakest_group}]
    error_frames: list[dict]      # 偏差最大的帧 [{frame, score, errors: {group: deg}}]


def compare_videos(
    ref_kpts: np.ndarray,
    stu_kpts: np.ndarray,
    ref_scores: np.ndarray,
    stu_scores: np.ndarray,
    n_segments: int = 8,
    error_threshold_deg: float = 20.0,
) -> ComparisonResult:
    """对比标准视频与学员视频，输出逐帧+逐部位评分。

    返回 ComparisonResult。
    """
    # 1. 归一化
    ref_norm = _normalize_skeleton(ref_kpts)
    stu_norm = _normalize_skeleton(stu_kpts)

    # 2. DTW 对齐
    ref_angles, stu_angles, path = dtw_align(ref_norm, stu_norm)

    # 3. 逐帧、逐部位误差
    angle_names = list(BODY_ANGLE_DEFS.keys())
    # 按对齐路径取对应帧
    aligned_ref = ref_angles[[p[0] for p in path]]  # (N, 8)
    aligned_stu = stu_angles[[p[1] for p in path]]  # (N, 8)
    frame_errors = np.abs(aligned_ref - aligned_stu)  # (N, 8) 度

    # 归一化骨骼坐标误差用于部位评分
    ref_kpts_aligned = ref_norm[[p[0] for p in path]]
    stu_kpts_aligned = stu_norm[[p[1] for p in path]]

    # 各部位逐帧误差（像素距离均值）
    group_frame_errors = {}
    group_scores_dict = {}
    for grp, indices in SCORING_GROUPS.items():
        dist = np.linalg.norm(
            ref_kpts_aligned[:, indices] - stu_kpts_aligned[:, indices], axis=-1
        ).mean(axis=1)  # (N,)
        group_frame_errors[grp] = dist
        # 转分数：误差 0 → 100 分，误差 >= 1.0（归一化单位）→ 0 分
        grp_score = np.clip(100.0 * (1.0 - dist / 1.0), 0, 100).mean()
        group_scores_dict[grp] = float(grp_score)

    # 4. 逐帧总分（8 角度的平均误差映射到 0~100）
    mean_angle_err = frame_errors.mean(axis=1)  # (N,)
    # 误差 0° → 100 分，误差 >= 45° → 0 分
    frame_scores = np.clip(100.0 * (1.0 - mean_angle_err / 45.0), 0, 100)
    overall_score = float(frame_scores.mean())

    # 5. 分段评分
    seg_len = max(len(path) // n_segments, 1)
    segment_scores = []
    for i in range(n_segments):
        s = i * seg_len
        e = min(s + seg_len, len(path))
        if s >= len(path):
            break
        seg_score = float(frame_scores[s:e].mean())
        # 找最弱部位
        weakest = min(
            SCORING_GROUPS.keys(),
            key=lambda g: np.clip(
                100.0 * (1.0 - group_frame_errors[g][s:e].mean() / 1.0), 0, 100
            ),
        )
        segment_scores.append({
            "segment": i + 1,
            "start_pct": round(s / len(path) * 100),
            "end_pct": round(e / len(path) * 100),
            "score": round(seg_score, 1),
            "weakest_group": weakest,
        })

    # 6. 偏差最大的帧
    worst_indices = np.argsort(frame_scores)[:5]
    error_frames = []
    for idx in worst_indices:
        grp_errs = {g: round(float(group_frame_errors[g][idx]) * 100, 1)
                    for g in SCORING_GROUPS}
        error_frames.append({
            "aligned_frame": int(idx),
            "student_frame": path[idx][1],
            "score": round(float(frame_scores[idx]), 1),
            "group_errors": grp_errs,
        })

    return ComparisonResult(
        overall_score=round(overall_score, 1),
        frame_scores=frame_scores,
        group_scores=group_scores_dict,
        group_frame_errors=group_frame_errors,
        path=path,
        segment_scores=segment_scores,
        error_frames=error_frames,
    )
