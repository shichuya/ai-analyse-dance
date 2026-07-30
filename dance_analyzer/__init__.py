"""舞蹈动作精细化分析工具包（全身 133 关键点，含手指）。"""

from .extractor import VideoPoseExtractor, KEYPOINT_GROUPS
from .analysis import (
    smooth_keypoints,
    compute_body_angles,
    compute_finger_curls,
    compute_motion_stats,
    BODY_ANGLE_DEFS,
    FINGER_NAMES,
)

__all__ = [
    "VideoPoseExtractor",
    "KEYPOINT_GROUPS",
    "smooth_keypoints",
    "compute_body_angles",
    "compute_finger_curls",
    "compute_motion_stats",
    "BODY_ANGLE_DEFS",
    "FINGER_NAMES",
]
