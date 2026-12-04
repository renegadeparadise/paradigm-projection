@echo off
cd /d %~dp0

REM 方向自检：点一下画面里的绿点，自动修正横竖屏旋转偏差
python 方向检测.py
pause
