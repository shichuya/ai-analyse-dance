# 💃 舞蹈动作精细化分析

上传舞蹈视频，AI 自动捕捉**全身 133 个关键点**（身体 17 + 双脚 6 + 面部 68 + **双手手指 42**），输出骨骼叠加回放视频、关节角度曲线、每根手指的弯曲度曲线和运动学统计。

基于 [RTMPose](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) 全身模型（RTMW）+ [rtmlib](https://github.com/Tau-J/rtmlib)，纯 CPU 即可运行，无需显卡。

## 功能

- 🦴 **骨骼叠加视频**：全身骨架绘制回原视频，左上角自动放大双手特写窗口，浏览器直接播放
- 📐 **关节角度曲线**：肘、肩、髋、膝共 8 个关节的角度随时间变化（交互式图表）
- 🖐️ **手指弯曲度**：左右手每根手指的弯曲度曲线（0=伸直，1=握拳）
- 📊 **运动统计**：各部位平均/峰值速度、关键点检出率
- ⬇️ **数据导出**：全部 133 关键点逐帧坐标 CSV 下载
- 🔧 时序平滑（低置信度插值 + 滑动平均）、抽帧加速、多档模型精度可选

## 快速开始

```bash
# 1. 克隆仓库
git clone <本仓库地址>
cd ai_analyse_dance

# 2. 安装依赖（建议 Python 3.10+）
pip install -r requirements.txt

# 3. 启动（首次运行会自动下载约 300MB 模型权重）
streamlit run app.py
```

浏览器打开 http://localhost:8501，上传视频即可。

## 使用建议

- 单人、光线充足、手部在画面中占比越大，手指捕捉效果越好
- 长视频先用侧边栏"抽帧间隔 2~3"快速预览，确认效果后再逐帧分析
- CPU 逐帧分析约 0.5~1 秒/帧；有 NVIDIA 显卡可安装 `onnxruntime-gpu` 提速约 10 倍

## 项目结构

```
app.py                    # Streamlit 界面入口
dance_analyzer/
  extractor.py            # 视频 → 133 关键点提取（RTMPose/ONNX）
  analysis.py             # 平滑、关节角度、手指弯曲度、运动统计
  visualize.py            # 骨骼叠加视频渲染（含双手特写）
self_test.py              # 端到端自检脚本：python self_test.py
```

## 致谢

- 模型：[RTMPose / RTMW](https://github.com/open-mmlab/mmpose)（OpenMMLab）
- 推理：[rtmlib](https://github.com/Tau-J/rtmlib) + ONNX Runtime
