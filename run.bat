@echo off
chcp 65001 >nul
cd /d %~dp0

rem 优先使用 conda 环境 kb-rag（本机已验证：py3.10 + torch2.12 + bge-m3）
set "PY=%USERPROFILE%\.conda\envs\kb-rag\python.exe"
if not exist "%PY%" set "PY=python"

echo 使用解释器: %PY%
"%PY%" -c "import sys;print('Python',sys.version.split()[0])"
echo.
echo 启动 http://127.0.0.1:5000 ...
"%PY%" app.py %*
pause
