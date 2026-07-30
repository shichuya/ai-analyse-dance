"""PDF 练习报告生成。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage,
)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

# 尝试注册中文字体（Windows 自带）
_CN_FONT = "SimHei"
try:
    pdfmetrics.registerFont(TTFont(_CN_FONT, "simhei.ttf"))
except Exception:
    _CN_FONT = "Helvetica"


def generate_report(
    out_path: str,
    dance_name: str,
    overall_score: float,
    group_scores: dict[str, float],
    segment_scores: list[dict],
    beat_info: dict | None = None,
    progress: dict | None = None,
    error_frames: list[dict] | None = None,
    screenshot_path: str | None = None,
) -> str:
    """生成一页 PDF 练习报告。"""
    doc = SimpleDocTemplate(
        out_path, pagesize=A4,
        topMargin=15 * mm, bottomMargin=15 * mm,
        leftMargin=15 * mm, rightMargin=15 * mm,
    )

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        "CNTitle", fontName=_CN_FONT, fontSize=22, leading=28, alignment=1,
    ))
    styles.add(ParagraphStyle(
        "CNBody", fontName=_CN_FONT, fontSize=11, leading=16,
    ))
    styles.add(ParagraphStyle(
        "CNH2", fontName=_CN_FONT, fontSize=14, leading=20, spaceBefore=10,
    ))

    elements = []

    # 标题
    elements.append(Paragraph("Dance Analysis Report", styles["CNTitle"]))
    elements.append(Spacer(1, 5 * mm))
    elements.append(Paragraph(f"<b>{dance_name}</b>", styles["CNBody"]))
    elements.append(Spacer(1, 3 * mm))

    # 总分
    score_color = "#27ae60" if overall_score >= 80 else "#f39c12" if overall_score >= 60 else "#e74c3c"
    elements.append(Paragraph(
        f'Total Score: <font color="{score_color}" size="28"><b>{overall_score:.1f}</b></font> / 100',
        styles["CNBody"],
    ))
    elements.append(Spacer(1, 5 * mm))

    # 部位得分表
    elements.append(Paragraph("Score by Body Part", styles["CNH2"]))
    table_data = [["Body Part", "Score", "Level"]]
    for grp, sc in group_scores.items():
        level = "Good" if sc >= 80 else "OK" if sc >= 60 else "Needs Work"
        table_data.append([grp, f"{sc:.1f}", level])
    t = Table(table_data, colWidths=[50 * mm, 30 * mm, 40 * mm])
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), _CN_FONT),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#34495e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8f9fa")]),
    ]))
    elements.append(t)
    elements.append(Spacer(1, 5 * mm))

    # 分段评分
    if segment_scores:
        elements.append(Paragraph("Segment Scores", styles["CNH2"]))
        seg_data = [["Segment", "Progress", "Score", "Weakest Part"]]
        for seg in segment_scores:
            seg_data.append([
                f"#{seg['segment']}",
                f"{seg['start_pct']}%-{seg['end_pct']}%",
                f"{seg['score']:.1f}",
                seg["weakest_group"],
            ])
        st = Table(seg_data, colWidths=[25 * mm, 35 * mm, 25 * mm, 45 * mm])
        st.setStyle(TableStyle([
            ("FONTNAME", (0, 0), (-1, -1), _CN_FONT),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c3e50")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ]))
        elements.append(st)
        elements.append(Spacer(1, 5 * mm))

    # 卡点信息
    if beat_info and beat_info.get("total_beats", 0) > 0:
        elements.append(Paragraph("Beat Sync", styles["CNH2"]))
        rate = beat_info["beat_hit_rate"] * 100
        elements.append(Paragraph(
            f"Hit Rate: <b>{rate:.1f}%</b> ({beat_info['hits']}/{beat_info['total_beats']} beats) | "
            f"Avg Offset: {beat_info['avg_offset_ms']:.0f}ms",
            styles["CNBody"],
        ))
        elements.append(Spacer(1, 3 * mm))

    # 进步追踪
    if progress and progress.get("count", 0) > 1:
        elements.append(Paragraph("Progress", styles["CNH2"]))
        imp = progress["improvement"]
        arrow = "Up" if imp > 0 else "Down" if imp < 0 else "Same"
        elements.append(Paragraph(
            f"Practice #{progress['count']} | "
            f"First: {progress['first_score']} -> Latest: {progress['latest_score']} | "
            f"Best: {progress['best_score']} | Change: {arrow} {abs(imp):.1f} pts",
            styles["CNBody"],
        ))
        elements.append(Spacer(1, 3 * mm))

    # 问题帧
    if error_frames:
        elements.append(Paragraph("Top Problem Areas", styles["CNH2"]))
        for ef in error_frames[:3]:
            parts = ", ".join(
                f"{k}({v:.0f}%)" for k, v in sorted(
                    ef["group_errors"].items(), key=lambda x: -x[1]
                )[:3]
            )
            elements.append(Paragraph(
                f"Frame #{ef['student_frame']} (Score {ef['score']}) - Worst: {parts}",
                styles["CNBody"],
            ))

    # 截图
    if screenshot_path and Path(screenshot_path).exists():
        elements.append(Spacer(1, 5 * mm))
        img = RLImage(screenshot_path, width=160 * mm, height=90 * mm)
        elements.append(img)

    doc.build(elements)
    return out_path
