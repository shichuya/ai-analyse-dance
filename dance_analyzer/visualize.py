"""结果可视化：骨骼叠加视频（含双手放大特写）渲染。"""

from __future__ import annotations

from typing import Callable, Optional

import cv2
import numpy as np

from .analysis import HAND_OFFSETS

_PANEL_COLOR = {"left": (80, 200, 255), "right": (255, 160, 80)}  # BGR 边框色
_PANEL_LABEL = {"left": "L HAND", "right": "R HAND"}


def _hand_inset(
    frame: np.ndarray,
    canvas: np.ndarray,
    kpts: np.ndarray,
    scores: np.ndarray,
    side: str,
    panel_h: int,
) -> Optional[np.ndarray]:
    """从原帧裁出手部区域放大，返回带边框的特写小图（无有效手时返回 None）。"""
    offset = HAND_OFFSETS[side]
    hand = kpts[offset : offset + 21]
    hand_scores = scores[offset : offset + 21]
    valid = hand_scores >= 0.3
    if valid.sum() < 8:
        return None

    pts = hand[valid]
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    span = max(x1 - x0, y1 - y0, 40)
    margin = span * 0.35
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = span / 2 + margin

    h, w = frame.shape[:2]
    xa, xb = int(max(0, cx - half)), int(min(w, cx + half))
    ya, yb = int(max(0, cy - half)), int(min(h, cy + half))
    if xb - xa < 10 or yb - ya < 10:
        return None

    crop = canvas[ya:yb, xa:xb]  # 用已画骨骼的画布，特写里自带手指骨架
    scale = panel_h / crop.shape[0]
    crop = cv2.resize(crop, (int(crop.shape[1] * scale), panel_h))
    color = _PANEL_COLOR[side]
    crop = cv2.copyMakeBorder(crop, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=color)
    cv2.putText(
        crop, _PANEL_LABEL[side], (8, 22),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA,
    )
    return crop


def render_overlay_video(
    video_path: str,
    out_path: str,
    keypoints: np.ndarray,
    scores: np.ndarray,
    frame_indices: list[int],
    fps: float,
    kpt_thr: float = 0.3,
    hand_zoom: bool = True,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> str:
    """把骨骼（含 42 个手指点）叠加回视频，输出浏览器可播的 H.264 MP4。"""
    import imageio.v2 as imageio
    from rtmlib import draw_skeleton

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"无法打开视频：{video_path}")

    writer = imageio.get_writer(
        out_path, fps=max(fps, 1.0), codec="libx264",
        quality=7, pixelformat="yuv420p", macro_block_size=2,
    )

    index_map = {orig: i for i, orig in enumerate(frame_indices)}
    total = len(frame_indices)
    frame_idx = 0
    written = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            i = index_map.get(frame_idx)
            if i is not None:
                kpts = keypoints[i]
                sc = scores[i]
                canvas = frame
                if np.isfinite(kpts).all() and sc.max() > 0:
                    canvas = draw_skeleton(
                        frame.copy(),
                        kpts[None].astype(np.float32),
                        sc[None].astype(np.float32),
                        openpose_skeleton=False,
                        kpt_thr=kpt_thr,
                        radius=2,
                        line_width=2,
                    )
                    if hand_zoom:
                        panel_h = max(canvas.shape[0] // 4, 96)
                        x_cursor = 8
                        for side in ("left", "right"):
                            inset = _hand_inset(frame, canvas, kpts, sc, side, panel_h)
                            if inset is not None:
                                ih, iw = inset.shape[:2]
                                if x_cursor + iw < canvas.shape[1]:
                                    canvas[8 : 8 + ih, x_cursor : x_cursor + iw] = inset
                                    x_cursor += iw + 8
                writer.append_data(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
                written += 1
                if progress_cb:
                    progress_cb(written, total)
            frame_idx += 1
    finally:
        cap.release()
        writer.close()
    return out_path
