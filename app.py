"""应用入口：python app.py [--host 0.0.0.0] [--port 5000] [--debug]

保留这个文件是为了让老的启动方式继续可用（run.bat / run.sh 都指向它）。
真正的应用工厂在 src/web/app.py。

旧版本（单文件演示壳）已归档到 data/_archive/legacy/app_v1.py。
"""
from __future__ import annotations

import argparse

from config import settings
from src.core import log
from src.web.app import create_app

app = create_app()


def main() -> None:
    parser = argparse.ArgumentParser(description="本地多知识库 RAG 检索服务")
    parser.add_argument("--host", default=settings.host)
    parser.add_argument("--port", type=int, default=settings.port)
    parser.add_argument("--debug", action="store_true", default=settings.debug)
    args = parser.parse_args()

    log.get("main").info("启动 http://%s:%s", args.host, args.port)
    app.run(host=args.host, port=args.port, debug=args.debug, use_reloader=False)


if __name__ == "__main__":
    main()
