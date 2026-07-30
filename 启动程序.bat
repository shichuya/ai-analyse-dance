@echo off
chcp 65001 >nul
cd /d %~dp0
echo 正在启动舞蹈动作分析应用，浏览器将自动打开...
python -m streamlit run app.py
pause
