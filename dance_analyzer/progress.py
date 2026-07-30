"""进步追踪：本地 JSON 持久化历史分数。"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

HISTORY_FILE = Path(__file__).parent.parent / "practice_history.json"


def _load_history() -> list[dict]:
    if HISTORY_FILE.exists():
        return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    return []


def _save_history(records: list[dict]) -> None:
    HISTORY_FILE.write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def add_record(
    dance_name: str,
    overall_score: float,
    group_scores: dict[str, float],
    beat_hit_rate: Optional[float] = None,
    note: str = "",
) -> dict:
    """新增一条练习记录。"""
    records = _load_history()
    entry = {
        "id": len(records) + 1,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "dance_name": dance_name,
        "overall_score": round(overall_score, 1),
        "group_scores": {k: round(v, 1) for k, v in group_scores.items()},
        "beat_hit_rate": round(beat_hit_rate, 3) if beat_hit_rate is not None else None,
        "note": note,
    }
    records.append(entry)
    _save_history(records)
    return entry


def get_history(dance_name: Optional[str] = None) -> list[dict]:
    """获取练习记录（可按舞蹈名称过滤）。"""
    records = _load_history()
    if dance_name:
        records = [r for r in records if r["dance_name"] == dance_name]
    return records


def get_progress_summary(dance_name: str) -> dict:
    """生成进步摘要：首次/最近分数、最高分、进步幅度。"""
    records = get_history(dance_name)
    if not records:
        return {"count": 0}
    scores = [r["overall_score"] for r in records]
    return {
        "count": len(records),
        "first_score": scores[0],
        "latest_score": scores[-1],
        "best_score": max(scores),
        "improvement": round(scores[-1] - scores[0], 1),
        "scores": scores,
        "timestamps": [r["timestamp"] for r in records],
    }
