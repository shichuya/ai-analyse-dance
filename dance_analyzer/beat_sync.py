"""音乐节拍提取 + 动作卡点分析。"""

from __future__ import annotations

import numpy as np


def extract_beats(audio_path: str, sr: int = 22050) -> tuple[np.ndarray, float]:
    """从音频文件提取节拍时间点（秒）和 BPM。"""
    import librosa

    y, sr_loaded = librosa.load(audio_path, sr=sr, mono=True)
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr_loaded)
    beat_times = librosa.frames_to_time(beat_frames, sr=sr_loaded)
    bpm = float(np.atleast_1d(tempo)[0])
    return beat_times, bpm


def extract_audio_from_video(video_path: str, out_wav: str) -> str:
    """从视频中提取音频为 WAV（使用 imageio-ffmpeg）。"""
    import subprocess
    from imageio_ffmpeg import get_ffmpeg_exe

    ffmpeg = get_ffmpeg_exe()
    subprocess.run(
        [ffmpeg, "-y", "-i", video_path, "-vn", "-ar", "22050",
         "-ac", "1", "-f", "wav", out_wav],
        capture_output=True, check=True,
    )
    return out_wav


def compute_motion_energy(keypoints: np.ndarray, fps: float) -> np.ndarray:
    """计算每帧的全身动作能量（所有关键点速度之和）。

    返回 (T-1,) 的能量曲线。
    """
    # 身体关键点（0-16）的帧间位移
    body = keypoints[:, :17]  # (T, 17, 2)
    velocity = np.linalg.norm(np.diff(body, axis=0), axis=-1)  # (T-1, 17)
    energy = velocity.sum(axis=1)  # (T-1,)
    return energy


def find_motion_peaks(energy: np.ndarray, fps: float, min_distance_sec: float = 0.2) -> np.ndarray:
    """找动作能量峰值帧，返回峰值对应的时间（秒）。"""
    from scipy.signal import find_peaks

    min_dist = max(int(min_distance_sec * fps), 1)
    # 阈值：能量中位数的 1.5 倍
    threshold = np.median(energy) * 1.5
    peaks, _ = find_peaks(energy, height=threshold, distance=min_dist)
    peak_times = peaks / fps
    return peak_times


def compute_beat_sync_score(
    beat_times: np.ndarray,
    motion_peak_times: np.ndarray,
    tolerance_sec: float = 0.15,
) -> dict:
    """计算卡点率：动作峰值与节拍的时间匹配度。

    tolerance_sec: 容差窗口（±150ms 内算踩上拍子）
    返回 {"beat_hit_rate": float, "avg_offset_ms": float, "details": [...]}
    """
    if len(beat_times) == 0 or len(motion_peak_times) == 0:
        return {"beat_hit_rate": 0.0, "avg_offset_ms": 0.0, "details": []}

    hits = 0
    offsets = []
    details = []

    for bt in beat_times:
        # 找最近的动作峰值
        diffs = motion_peak_times - bt
        closest_idx = np.argmin(np.abs(diffs))
        offset = diffs[closest_idx]
        hit = abs(offset) <= tolerance_sec
        if hit:
            hits += 1
            offsets.append(offset)
        details.append({
            "beat_time": round(float(bt), 3),
            "nearest_peak_time": round(float(motion_peak_times[closest_idx]), 3),
            "offset_ms": round(float(offset) * 1000, 1),
            "hit": hit,
        })

    beat_hit_rate = hits / len(beat_times) if len(beat_times) > 0 else 0.0
    avg_offset = float(np.mean(np.abs(offsets))) * 1000 if offsets else 0.0

    return {
        "beat_hit_rate": round(beat_hit_rate, 3),
        "avg_offset_ms": round(avg_offset, 1),
        "total_beats": len(beat_times),
        "hits": hits,
        "details": details,
    }
