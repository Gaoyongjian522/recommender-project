#!/usr/bin/env bash
# 推荐系统 Web 演示 - 一键启动（macOS / Linux）
set -e
cd "$(dirname "$0")"

echo "============================================"
echo "  推荐系统 Web 演示 - 一键启动"
echo "============================================"

# 1) 检查 Python
if ! command -v python3 >/dev/null 2>&1; then
    echo "[错误] 未检测到 python3，请先安装 Python 3.9 ~ 3.12"
    exit 1
fi
echo "[1/4] 检测到 $(python3 --version)"

# 2) 创建虚拟环境
if [ ! -f ".venv/bin/python" ]; then
    echo "[2/4] 首次运行，正在创建虚拟环境..."
    python3 -m venv .venv
else
    echo "[2/4] 虚拟环境已存在，跳过"
fi

# 3) 安装依赖
echo "[3/4] 检查并安装依赖（首次约 1-3 分钟，使用清华镜像加速）..."
./.venv/bin/python -m pip install --upgrade pip -q -i https://pypi.tuna.tsinghua.edu.cn/simple
./.venv/bin/python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 4) 启动
echo "[4/4] 正在启动服务，加载数据与模型约需 20-40 秒..."
( sleep 3; open http://127.0.0.1:5000/login 2>/dev/null || xdg-open http://127.0.0.1:5000/login 2>/dev/null ) &
./.venv/bin/python app.py
