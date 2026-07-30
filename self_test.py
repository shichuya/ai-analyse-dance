"""端到端自检脚本：人物图 → 合成测试视频 → 提取 → 分析 → 渲染。

运行：python self_test.py
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import cv2
import numpy as np

TEST_DIR = Path(__file__).parent / "test_output"
TEST_DIR.mkdir(exist_ok=True)

IMG_URL = (
    "https://raw.githubusercontent.com/open-mmlab/mmpose/main/"
    "tests/data/coco/000000000785.jpg"
)


def make_test_video(img_path: Path, video_path: Path, n_frames: int = 60) -> None:
    """把静态人物图做平移+缩放动画，合成 mp4 测试视频。"""
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h)
    )
    for i in range(n_frames):
        t = i / n_frames
        scale = 1.0 + 0.08 * np.sin(2 * np.pi * t)
        dx = int(20 * np.sin(2 * np.pi * t))
        M = np.float32([[scale, 0, dx + (1 - scale) * w / 2], [0, scale, (1 - scale) * h / 2]])
        frame = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        writer.write(frame)
    writer.release()
    print(f"[1/4] 测试视频已生成: {video_path} ({n_frames} 帧)")


def main() -> None:
    img_path = TEST_DIR / "person.jpg"
    if not img_path.exists():
        urllib.request.urlretrieve(IMG_URL, img_path)
    print(f"[0/4] 测试人物图: {img_path}")

    video_path = TEST_DIR / "test_input.mp4"
    make_test_video(img_path, video_path)

    from dance_analyzer import (
        VideoPoseExtractor,
        smooth_keypoints,
        compute_body_angles,
        compute_finger_curls,
        compute_motion_stats,
    )
    from dance_analyzer.visualize import render_overlay_video

    extractor = VideoPoseExtractor(mode="balanced", device="cpu")
    result = extractor.extract(str(video_path), frame_stride=2)
    det_rate = (result.scores[:, :17] >= 0.3).mean()
    print(f"[2/4] 提取完成: keypoints={result.keypoints.shape}, 身体检出率={det_rate:.1%}")
    assert result.keypoints.shape[1:] == (133, 2)
    assert det_rate > 0.5, "身体关键点检出率过低"

    kpts = smooth_keypoints(result.keypoints, result.scores)
    angles = compute_body_angles(kpts)
    curls = compute_finger_curls(kpts)
    stats = compute_motion_stats(kpts, result.scores, result.fps)
    print("[3/4] 分析完成:")
    print("  关节角度均值(°):", angles.mean().round(1).to_dict())
    print("  左手弯曲度均值:", curls["left"].mean().round(2).to_dict())
    print(stats.to_string(index=False))

    out_path = TEST_DIR / "overlay.mp4"
    render_overlay_video(
        str(video_path), str(out_path), kpts, result.scores,
        result.frame_indices, fps=result.fps,
    )
    assert out_path.exists() and out_path.stat().st_size > 10_000
    print(f"[4/4] 叠加视频已输出: {out_path} ({out_path.stat().st_size/1024:.0f} KB)")
    print("\n[OK] 全链路自检通过")


if __name__ == "__main__":
    main()
