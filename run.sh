#!/bin/bash
# 优先使用 conda 环境 kb-rag
cd "$(dirname "$0")"
PY="${HOME}/.conda/envs/kb-rag/python"
[ -x "$PY" ] || PY="${HOME}/.conda/envs/kb-rag/python.exe"
[ -x "$PY" ] || PY="python"

echo "使用解释器: $PY"
echo "启动 http://127.0.0.1:5000 ..."
exec "$PY" app.py "$@"
