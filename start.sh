#!/bin/bash
echo "========================================"
echo " MathTutor Agent - 启动服务"
echo "========================================"
echo ""

cd "$(dirname "$0")/backend"

echo "[1/2] 检查虚拟环境..."
if [ ! -f "../venv/bin/python" ]; then
    echo "虚拟环境不存在，正在创建..."
    python3 -m venv ../venv
    echo "正在安装依赖..."
    ../venv/bin/pip install -r ../requirements.txt
fi

echo "[2/2] 启动服务..."
../venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
