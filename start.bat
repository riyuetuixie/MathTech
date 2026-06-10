@echo off
echo ========================================
echo  MathTutor Agent - 启动服务
echo ========================================
echo.

cd /d %~dp0backend

echo [1/2] 检查虚拟环境...
if not exist "..\venv\Scripts\python.exe" (
    echo 虚拟环境不存在，正在创建...
    python -m venv ..\venv
    echo 正在安装依赖...
    ..\venv\Scripts\pip.exe install -r ..\requirements.txt
)

echo [2/2] 启动服务...
..\venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

pause
