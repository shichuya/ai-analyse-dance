"""舞蹈动作精细化分析 - Streamlit 应用入口（完整版）。

运行：streamlit run app.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dance_analyzer import (
    VideoPoseExtractor,
    smooth_keypoints,
    compute_body_angles,
    compute_finger_curls,
    compute_motion_stats,
    FINGER_NAMES,
)
from dance_analyzer.visualize import render_overlay_video
from dance_analyzer.comparison import compare_videos, SCORING_GROUPS
from dance_analyzer.beat_sync import (
    extract_audio_from_video,
    extract_beats,
    compute_motion_energy,
    find_motion_peaks,
    compute_beat_sync_score,
)
from dance_analyzer.mirror import auto_detect_mirror
from dance_analyzer.progress import add_record, get_history, get_progress_summary
from dance_analyzer.report import generate_report

st.set_page_config(page_title="舞蹈动作精细化分析", page_icon="💃", layout="wide")

MODE_LABELS = {
    "lightweight": "轻量（最快，精度一般）",
    "balanced": "均衡",
    "performance": "高精度（推荐）",
}


@st.cache_resource(show_spinner="正在加载姿态模型（首次运行会下载权重）…")
def get_extractor(mode: str) -> VideoPoseExtractor:
    return VideoPoseExtractor(mode=mode, device="cpu")


def _extract_video(video_path: str, extractor, frame_stride, max_side, min_cutoff, beta, prog_prefix=""):
    """提取并平滑关键点，返回 (result, kpts_smooth)。"""
    from dance_analyzer.extractor import ExtractionResult
    prog = st.progress(0.0, text=f"{prog_prefix}提取关键点…")
    result = extractor.extract(
        video_path, frame_stride=frame_stride, max_side=max_side,
        progress_cb=lambda cur, total: prog.progress(
            min(cur / max(total, 1), 1.0),
            text=f"{prog_prefix}提取关键点 {cur}/{total} 帧",
        ),
    )
    kpts = smooth_keypoints(
        result.keypoints, result.scores, fps=result.fps,
        min_cutoff=min_cutoff, beta=beta,
    )
    prog.progress(1.0, text=f"{prog_prefix}完成")
    return result, kpts


# ═══════════════════════════════════════════════════════════════════════════════
# 侧边栏参数
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.header("⚙️ 参数设置")
    mode_key = st.selectbox("模型精度", list(MODE_LABELS), index=2, format_func=lambda k: MODE_LABELS[k])
    frame_stride = st.slider("抽帧间隔", 1, 5, 1)
    max_side = st.select_slider("推理分辨率", [640, 960, 1280, 1920], value=1920)
    st.markdown("**One-Euro 滤波**")
    min_cutoff = st.slider("平滑强度", 0.5, 5.0, 1.5, 0.1)
    beta = st.slider("快动作跟随", 0.001, 0.05, 0.007, 0.001, format="%.3f")
    st.divider()
    st.markdown("**对比设置**")
    auto_mirror = st.checkbox("自动检测镜像翻转", value=True)
    n_segments = st.slider("分段数量", 4, 16, 8)

# ═══════════════════════════════════════════════════════════════════════════════
# 主界面标签
# ═══════════════════════════════════════════════════════════════════════════════
st.title("💃 舞蹈动作精细化分析")

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 基础分析", "🎯 对比打分", "🎵 卡点分析", "📈 进步追踪"
])

# ═══════════════ Tab 1：基础分析（原有功能）═══════════════════════════════════
with tab1:
    uploaded = st.file_uploader(
        "上传舞蹈视频", type=["mp4", "mov", "avi", "mkv", "webm"], key="basic_upload",
    )
    if uploaded and st.button("开始基础分析", type="primary", key="btn_basic"):
        workdir = Path(tempfile.mkdtemp(prefix="dance_"))
        in_path = workdir / uploaded.name
        in_path.write_bytes(uploaded.getbuffer())

        extractor = get_extractor(mode_key)
        result, kpts_smooth = _extract_video(
            str(in_path), extractor, frame_stride, max_side, min_cutoff, beta
        )

        body_angles = compute_body_angles(kpts_smooth)
        finger_curls = compute_finger_curls(kpts_smooth)
        stats = compute_motion_stats(kpts_smooth, result.scores, result.fps)
        time_axis = np.array(result.frame_indices) / (result.fps * frame_stride)

        out_path = workdir / "overlay.mp4"
        render_overlay_video(
            str(in_path), str(out_path), kpts_smooth, result.scores,
            result.frame_indices, fps=result.fps,
        )

        st.session_state["basic"] = {
            "out_video": out_path.read_bytes(),
            "body_angles": body_angles, "finger_curls": finger_curls,
            "stats": stats, "time_axis": time_axis,
        }

    data = st.session_state.get("basic")
    if data:
        st.video(data["out_video"], format="video/mp4")
        st.dataframe(data["stats"], use_container_width=True, hide_index=True)

        t = data["time_axis"]
        angles_df = data["body_angles"].copy()
        angles_df["时间(s)"] = t[:len(angles_df)]
        sel = st.multiselect("关节角度", list(data["body_angles"].columns), default=["左肘", "右肘", "左膝", "右膝"])
        if sel:
            st.plotly_chart(px.line(angles_df, x="时间(s)", y=sel), use_container_width=True)

        tab_l, tab_r = st.tabs(["左手手指", "右手手指"])
        for tab, side in ((tab_l, "left"), (tab_r, "right")):
            with tab:
                curls = data["finger_curls"][side].copy()
                curls["时间(s)"] = t[:len(curls)]
                st.plotly_chart(px.line(curls, x="时间(s)", y=FINGER_NAMES), use_container_width=True)

# ═══════════════ Tab 2：对比打分 ═══════════════════════════════════════════════
with tab2:
    st.markdown("上传**老师标准视频**和**学员练习视频**，系统自动对齐并评分。")
    col_ref, col_stu = st.columns(2)
    with col_ref:
        ref_file = st.file_uploader("老师标准视频", type=["mp4", "mov", "avi", "mkv", "webm"], key="ref_upload")
    with col_stu:
        stu_file = st.file_uploader("学员练习视频", type=["mp4", "mov", "avi", "mkv", "webm"], key="stu_upload")

    dance_name = st.text_input("舞蹈名称（用于进步追踪）", value="我的舞蹈")

    if ref_file and stu_file and st.button("开始对比打分", type="primary", key="btn_compare"):
        workdir = Path(tempfile.mkdtemp(prefix="cmp_"))
        ref_path = workdir / f"ref_{ref_file.name}"
        stu_path = workdir / f"stu_{stu_file.name}"
        ref_path.write_bytes(ref_file.getbuffer())
        stu_path.write_bytes(stu_file.getbuffer())

        extractor = get_extractor(mode_key)
        ref_result, ref_kpts = _extract_video(
            str(ref_path), extractor, frame_stride, max_side, min_cutoff, beta, "标准视频："
        )
        stu_result, stu_kpts = _extract_video(
            str(stu_path), extractor, frame_stride, max_side, min_cutoff, beta, "学员视频："
        )

        # 镜像检测
        mirrored = False
        if auto_mirror:
            mirrored, stu_kpts = auto_detect_mirror(ref_kpts, stu_kpts, stu_result.frame_size[0])
            if mirrored:
                st.info("🔄 检测到学员视频方向相反，已自动镜像翻转")

        # 对比
        cmp = compare_videos(ref_kpts, stu_kpts, ref_result.scores, stu_result.scores, n_segments=n_segments)

        # 保存记录
        add_record(dance_name, cmp.overall_score, cmp.group_scores)

        st.session_state["compare"] = {
            "cmp": cmp, "dance_name": dance_name,
            "ref_kpts": ref_kpts, "stu_kpts": stu_kpts,
            "ref_result": ref_result, "stu_result": stu_result,
            "workdir": workdir, "mirrored": mirrored,
        }

    cdata = st.session_state.get("compare")
    if cdata:
        cmp = cdata["cmp"]

        # 大分数展示
        score_color = "green" if cmp.overall_score >= 80 else "orange" if cmp.overall_score >= 60 else "red"
        st.markdown(f"## 总分：<span style='color:{score_color};font-size:48px'>{cmp.overall_score}</span> / 100", unsafe_allow_html=True)

        # 部位雷达图
        col1, col2 = st.columns([1, 1])
        with col1:
            grps = list(cmp.group_scores.keys())
            vals = [cmp.group_scores[g] for g in grps]
            fig = go.Figure(go.Scatterpolar(r=vals + [vals[0]], theta=grps + [grps[0]], fill="toself"))
            fig.update_layout(polar=dict(radialaxis=dict(range=[0, 100])), height=350, margin=dict(t=30, b=30))
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            st.markdown("**各部位得分**")
            for g, s in sorted(cmp.group_scores.items(), key=lambda x: x[1]):
                bar_color = "🟢" if s >= 80 else "🟡" if s >= 60 else "🔴"
                st.markdown(f"{bar_color} **{g}**：{s:.1f} 分")

        # 逐帧分数曲线
        st.subheader("逐帧评分曲线")
        fig_fs = px.line(y=cmp.frame_scores, labels={"x": "对齐帧", "y": "分数"})
        fig_fs.add_hline(y=60, line_dash="dash", line_color="orange", annotation_text="及格线")
        st.plotly_chart(fig_fs, use_container_width=True)

        # 分段评分
        st.subheader("分段评分")
        seg_df = pd.DataFrame(cmp.segment_scores)
        fig_seg = px.bar(seg_df, x="segment", y="score", color="weakest_group",
                         labels={"segment": "段", "score": "分数", "weakest_group": "最弱部位"})
        fig_seg.add_hline(y=60, line_dash="dash", line_color="orange")
        st.plotly_chart(fig_seg, use_container_width=True)

        # 最差帧
        st.subheader("偏差最大的帧（重点纠正）")
        for ef in cmp.error_frames[:3]:
            worst_parts = sorted(ef["group_errors"].items(), key=lambda x: -x[1])[:3]
            parts_str = "、".join(f"**{k}**(偏差{v:.0f}%)" for k, v in worst_parts)
            st.markdown(f"- 第 {ef['student_frame']} 帧（{ef['score']:.0f}分）→ {parts_str}")

        # PDF 报告
        if st.button("📄 生成 PDF 练习报告", key="btn_pdf"):
            progress = get_progress_summary(cdata["dance_name"])
            pdf_path = str(cdata["workdir"] / "report.pdf")
            generate_report(
                pdf_path, cdata["dance_name"], cmp.overall_score,
                cmp.group_scores, cmp.segment_scores,
                progress=progress, error_frames=cmp.error_frames,
            )
            st.download_button(
                "⬇️ 下载 PDF 报告", Path(pdf_path).read_bytes(),
                file_name=f"{cdata['dance_name']}_report.pdf", mime="application/pdf",
            )

# ═══════════════ Tab 3：卡点分析 ═══════════════════════════════════════════════
with tab3:
    st.markdown("上传带音乐的舞蹈视频，分析动作是否踩在节拍上。")
    beat_file = st.file_uploader("上传视频", type=["mp4", "mov", "avi", "mkv", "webm"], key="beat_upload")

    if beat_file and st.button("分析卡点", type="primary", key="btn_beat"):
        workdir = Path(tempfile.mkdtemp(prefix="beat_"))
        vid_path = workdir / beat_file.name
        vid_path.write_bytes(beat_file.getbuffer())

        extractor = get_extractor(mode_key)
        result, kpts = _extract_video(
            str(vid_path), extractor, frame_stride, max_side, min_cutoff, beta, "卡点分析："
        )

        # 提取音频 + 节拍
        wav_path = str(workdir / "audio.wav")
        try:
            extract_audio_from_video(str(vid_path), wav_path)
            beat_times, bpm = extract_beats(wav_path)
        except Exception as e:
            st.error(f"音频提取失败：{e}")
            beat_times, bpm = np.array([]), 0.0

        # 动作能量 + 峰值
        energy = compute_motion_energy(kpts, result.fps)
        peak_times = find_motion_peaks(energy, result.fps)

        # 卡点评分
        sync = compute_beat_sync_score(beat_times, peak_times)

        st.session_state["beat"] = {
            "sync": sync, "bpm": bpm, "energy": energy,
            "beat_times": beat_times, "peak_times": peak_times, "fps": result.fps,
        }

    bdata = st.session_state.get("beat")
    if bdata:
        sync = bdata["sync"]
        col1, col2, col3 = st.columns(3)
        col1.metric("卡点率", f"{sync['beat_hit_rate']*100:.1f}%")
        col2.metric("平均偏移", f"{sync['avg_offset_ms']:.0f} ms")
        col3.metric("BPM", f"{bdata['bpm']:.0f}")

        # 能量曲线 + 节拍标记
        t_energy = np.arange(len(bdata["energy"])) / bdata["fps"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=t_energy, y=bdata["energy"], name="动作能量", line=dict(color="blue")))
        for bt in bdata["beat_times"]:
            fig.add_vline(x=bt, line_dash="dot", line_color="red", opacity=0.4)
        for pt in bdata["peak_times"]:
            fig.add_vline(x=pt, line_dash="solid", line_color="green", opacity=0.5)
        fig.update_layout(
            height=350, xaxis_title="时间(s)", yaxis_title="能量",
            margin=dict(t=30, b=30),
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption("红色虚线=音乐节拍 | 绿色实线=动作峰值 | 两者重合=踩中卡点")

        # 逐拍详情
        if sync["details"]:
            det_df = pd.DataFrame(sync["details"])
            det_df["状态"] = det_df["hit"].map({True: "✅ 踩中", False: "❌ 未踩中"})
            st.dataframe(det_df[["beat_time", "nearest_peak_time", "offset_ms", "状态"]],
                         use_container_width=True, hide_index=True)

# ═══════════════ Tab 4：进步追踪 ═══════════════════════════════════════════════
with tab4:
    st.markdown("查看历史练习记录和进步曲线。")
    records = get_history()
    if not records:
        st.info("暂无练习记录。在「对比打分」标签页完成一次分析后，记录会自动保存。")
    else:
        # 选择舞蹈
        names = list(set(r["dance_name"] for r in records))
        sel_name = st.selectbox("选择舞蹈", names)
        progress = get_progress_summary(sel_name)

        if progress["count"] > 0:
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("练习次数", progress["count"])
            col2.metric("最新分数", progress["latest_score"])
            col3.metric("最高分", progress["best_score"])
            imp = progress["improvement"]
            col4.metric("总进步", f"{imp:+.1f}", delta=f"{imp:+.1f}")

            # 进步曲线
            fig = px.line(
                x=list(range(1, len(progress["scores"]) + 1)),
                y=progress["scores"],
                labels={"x": "练习次数", "y": "分数"},
                markers=True,
            )
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)

            # 历史记录表
            hist_df = pd.DataFrame(get_history(sel_name))
            st.dataframe(
                hist_df[["timestamp", "overall_score", "beat_hit_rate", "note"]],
                use_container_width=True, hide_index=True,
            )
