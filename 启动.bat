@echo off
cd /d %~dp0
REM 所有参数都在 config.json 里改（音视频延迟、轨迹大小/颜色等），改完双击本文件生效
python main.py
pause
