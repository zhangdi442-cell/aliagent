@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 正在启动智能助手...
start "" http://127.0.0.1:8100
"D:\python\python.exe" app.py
pause