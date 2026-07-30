"""视频 → 全身 133 关键点提取（RTMPose / COCO-WholeBody）。

关键点布局（COCO-WholeBody 133 点）：
    0-16    身体 17 点（COCO）
    17-22   双脚 6 点
    23-90   面部 68 点
    91-111  左手 21 点（手腕根 + 5 指 × 4 节点）
    112-132 右手 21 点
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import cv2
import numpy as np

# 各部位在 133 点中的索引范围
KEYPOINT_GROUPS = {
    "body": (0, 17),
    "feet": (17, 23),
    "face": (23, 91),
    "left_hand": (91, 112),
    "right_hand": (112, 133),
}

# rtmlib 三档模式对应的模型规模（精度递增、速度递减）
VALID_MODES = ("lightweight", "balanced", "performance")


@dataclass
class ExtractionResult:
    """单个视频的提取结果。"""

    keypoints: np.ndarray  # (T, 133, 2) 像素坐标；未检出帧为 NaN
    scores: np.ndarray     # (T, 133) 置信度；未检出帧为 0
    fps: float
    frame_size: tuple[int, int]  # (width, height)
    frame_indices: list[int] = field(default_factory=list)  # 采样对应的原始帧号


class VideoPoseExtractor:
    """基于 rtmlib Wholebody 的视频关键点提取器（单人：取检测分数最高者）。"""

    def __init__(self, mode: str = "balanced", device: str = "cpu"):
        if mode not in VALID_MODES:
            raise ValueError(f"mode 必须是 {VALID_MODES} 之一，收到 {mode!r}")
        from rtmlib import Wholebody  # 延迟导入，首次会自动下载 ONNX 模型

        self.mode = mode
        self._model = Wholebody(mode=mode, backend="onnxruntime", device=device)

    def extract(
        self,
        video_path: str,
        frame_stride: int = 1,
        max_side: int = 1280,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> ExtractionResult:
        """逐帧提取关键点。

        frame_stride: 抽帧间隔（1=每帧，2=隔帧……），用于加速长视频
        max_side: 长边超过该值时等比缩小推理（坐标会映射回原始分辨率）
        progress_cb: 进度回调 (当前帧号, 总帧数)
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f"无法打开视频：{video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        scale = 1.0
        if max(width, height) > max_side:
            scale = max_side / max(width, height)

        all_kpts: list[np.ndarray] = []
        all_scores: list[np.ndarray] = []
        frame_indices: list[int] = []

        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % frame_stride == 0:
                infer_frame = frame
                if scale < 1.0:
                    infer_frame = cv2.resize(
                        frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
                    )
                kpts, scores = self._model(infer_frame)
                if kpts is not None and len(kpts) > 0:
                    # 多人时取整体置信度最高的一个
                    best = int(np.argmax(scores.mean(axis=1)))
                    person_kpts = kpts[best].astype(np.float64) / scale
                    person_scores = scores[best].astype(np.float64)
                else:
                    person_kpts = np.full((133, 2), np.nan)
                    person_scores = np.zeros(133)
                all_kpts.append(person_kpts)
                all_scores.append(person_scores)
                frame_indices.append(frame_idx)
                if progress_cb:
                    progress_cb(frame_idx + 1, total)
            frame_idx += 1

        cap.release()
        if not all_kpts:
            raise ValueError("视频中没有可读取的帧")

        return ExtractionResult(
            keypoints=np.stack(all_kpts),
            scores=np.stack(all_scores),
            fps=fps / frame_stride,
            frame_size=(width, height),
            frame_indices=frame_indices,
        )
