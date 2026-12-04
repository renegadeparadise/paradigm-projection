@echo off
cd /d %~dp0

REM 四角校准：依次点击画面 左上、右上、右下、左下
python calibrate.py
pause
