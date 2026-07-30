"""舞蹈动作精细化分析 - Streamlit 应用入口。

运行：streamlit run app.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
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

st.set_page_config(page_title="舞蹈动作精细化分析", page_icon="💃", layout="wide")

MODE_LABELS = {
    "lightweight": "轻量（最快，精度一般）",
    "balanced": "均衡（推荐）",
    "performance": "高精度（最慢）",
}


@st.cache_resource(show_spinner="正在加载姿态模型（首次运行会下载权重）…")
def get_extractor(mode: str) -> VideoPoseExtractor:
    return VideoPoseExtractor(mode=mode, device="cpu")


def keypoints_to_csv(keypoints: np.ndarray, scores: np.ndarray, fps: float) -> bytes:
    """展平为逐帧长表 CSV：frame, time, kpt_id, x, y, score。"""
    T, K, _ = keypoints.shape
    frames = np.repeat(np.arange(T), K)
    kpt_ids = np.tile(np.arange(K), T)
    df = pd.DataFrame(
        {
            "frame": frames,
            "time_s": frames / fps,
            "kpt_id": kpt_ids,
            "x": keypoints[:, :, 0].ravel(),
            "y": keypoints[:, :, 1].ravel(),
            "score": scores.ravel(),
        }
    )
    return df.to_csv(index=False).encode("utf-8-sig")


def main() -> None:
    st.title("💃 舞蹈动作精细化分析")
    st.caption("全身 133 关键点（身体 17 + 脚 6 + 面部 68 + 双手手指 42）· RTMPose 驱动")

    with st.sidebar:
        st.header("参数设置")
        mode_key = st.selectbox(
            "模型精度",
            options=list(MODE_LABELS),
            index=1,
            format_func=lambda k: MODE_LABELS[k],
        )
        frame_stride = st.slider("抽帧间隔（1=逐帧分析）", 1, 5, 1)
        max_side = st.select_slider("推理分辨率上限（长边）", [640, 960, 1280, 1920], value=1280)
        smooth_window = st.slider("平滑窗口（帧）", 1, 15, 5)
        hand_zoom = st.checkbox("输出视频叠加双手特写", value=True)

    uploaded = st.file_uploader(
        "上传舞蹈视频（建议 ≤ 2 分钟，单人、光线充足效果最佳）",
        type=["mp4", "mov", "avi", "mkv", "webm"],
    )
    if uploaded is None:
        st.info("👆 上传一段视频开始分析")
        return

    if st.button("开始分析", type="primary", use_container_width=True):
        workdir = Path(tempfile.mkdtemp(prefix="dance_"))
        in_path = workdir / uploaded.name
        in_path.write_bytes(uploaded.getbuffer())

        extractor = get_extractor(mode_key)

        # ---- 1. 关键点提取 ----
        prog = st.progress(0.0, text="第 1/2 步：提取全身关键点…")
        result = extractor.extract(
            str(in_path),
            frame_stride=frame_stride,
            max_side=max_side,
            progress_cb=lambda cur, total: prog.progress(
                min(cur / max(total, 1), 1.0),
                text=f"第 1/2 步：提取关键点 {cur}/{total} 帧",
            ),
        )

        # ---- 2. 平滑 + 分析 ----
        kpts_smooth = smooth_keypoints(result.keypoints, result.scores, window=smooth_window)
        body_angles = compute_body_angles(kpts_smooth)
        finger_curls = compute_finger_curls(kpts_smooth)
        stats = compute_motion_stats(kpts_smooth, result.scores, result.fps)
        time_axis = np.array(result.frame_indices) / (result.fps * frame_stride)

        # ---- 3. 渲染叠加视频 ----
        out_path = workdir / "overlay.mp4"
        render_overlay_video(
            str(in_path),
            str(out_path),
            kpts_smooth,
            result.scores,
            result.frame_indices,
            fps=result.fps,
            hand_zoom=hand_zoom,
            progress_cb=lambda cur, total: prog.progress(
                min(cur / max(total, 1), 1.0),
                text=f"第 2/2 步：渲染骨骼叠加视频 {cur}/{total} 帧",
            ),
        )
        prog.progress(1.0, text="完成 ✅")

        st.session_state["analysis"] = {
            "out_video": out_path.read_bytes(),
            "body_angles": body_angles,
            "finger_curls": finger_curls,
            "stats": stats,
            "time_axis": time_axis,
            "csv": keypoints_to_csv(kpts_smooth, result.scores, result.fps),
        }

    data = st.session_state.get("analysis")
    if not data:
        return

    # ================= 结果展示 =================
    st.subheader("骨骼叠加回放（含手指骨架与双手特写）")
    col_v, col_s = st.columns([3, 2])
    with col_v:
        st.video(data["out_video"], format="video/mp4")
    with col_s:
        st.markdown("**各部位运动统计**")
        st.dataframe(
            data["stats"].style.format(
                {"平均速度(px/s)": "{:.1f}", "峰值速度(px/s)": "{:.1f}", "检出率": "{:.1%}"}
            ),
            use_container_width=True,
            hide_index=True,
        )
        st.download_button(
            "⬇️ 下载全部 133 关键点数据 (CSV)",
            data["csv"],
            file_name="keypoints_133.csv",
            mime="text/csv",
            use_container_width=True,
        )

    t = data["time_axis"]

    st.subheader("身体关节角度曲线")
    angles_df = data["body_angles"].copy()
    angles_df["时间(s)"] = t[: len(angles_df)]
    sel = st.multiselect(
        "选择关节", list(data["body_angles"].columns),
        default=["左肘", "右肘", "左膝", "右膝"],
    )
    if sel:
        fig = px.line(angles_df, x="时间(s)", y=sel, labels={"value": "角度(°)", "variable": "关节"})
        fig.update_layout(height=380, margin=dict(t=20, b=20))
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("手指弯曲度曲线（0=伸直，1=握拳）")
    tab_l, tab_r = st.tabs(["左手", "右手"])
    for tab, side in ((tab_l, "left"), (tab_r, "right")):
        with tab:
            curls = data["finger_curls"][side].copy()
            curls["时间(s)"] = t[: len(curls)]
            fig = px.line(
                curls, x="时间(s)", y=FINGER_NAMES,
                labels={"value": "弯曲度", "variable": "手指"},
            )
            fig.update_yaxes(range=[0, 1])
            fig.update_layout(height=340, margin=dict(t=20, b=20))
            st.plotly_chart(fig, use_container_width=True)


if __name__ == "__main__":
    main()
