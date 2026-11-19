"""本地模拟 OpenAI 兼容服务（仅用于测试，不参与生产）。

为什么需要它：没有 API key 的时候，"LLM 链路是否正确"就变成了无法验证的
假设——流式帧解析、usage 记账、追问改写、记忆抽取、引用接地，任何一环错了
都要等到接了真模型才发现。这个 mock 按真实协议的响应体返回，可以用来
把整条链路跑通。

启动：python tests/mock_llm.py --port 8099
然后在设置里填 base_url=http://127.0.0.1:8099/v1, model=mock, 启用 LLM。
"""
from __future__ import annotations

import argparse
import json
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL = "mock-rag"


def _reply(messages):
    """按最后一条 user 消息的内容编出"看起来合理"的回答。"""
    system = ""
    user = ""
    for m in messages:
        if m.get("role") == "system":
            system += m.get("content", "") + "\n"
        elif m.get("role") == "user":
            user = m.get("content", "")

    # 记忆抽取
    if "JSON 数组" in system or "抽取" in system:
        return json.dumps([
            {"type": "fact", "content": "用户在排查多实例应用的定时任务冲突",
             "key": "多实例定时任务", "confidence": 0.66},
        ], ensure_ascii=False)

    # 追问改写
    if "改写" in system:
        m = re.search(r"追问：(.+)", user)
        q = (m.group(1).strip() if m else user.strip())
        return f"多实例应用 定时任务 jobHandler {q}"

    # 摘要
    if "摘要" in system:
        return "用户在排查多实例部署下定时任务重复执行与 session 不可用的问题。"

    # 正常回答：引用资料编号，制造一条越界引用用于验证接地检测
    docs = re.findall(r"^\[(\d+)\]", user, re.M)
    n = len(docs) or 1
    refs = " ".join(f"[{i}]" for i in range(1, min(n, 3) + 1))
    return (f"根据知识库资料，定时任务在多实例下需要用分布式调度，"
            f"并避免依赖 session {refs}。\n\n"
            f"具体做法：\n1. 使用 jobHandler 统一入口\n2. 状态存 Redis\n"
            f"3. 登录限流改为验证码前置校验 {refs}")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # 安静一点
        pass

    def _json(self, payload, status=200):
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            self._json({"object": "list", "data": [{"id": MODEL,
                                                    "object": "model"}]})
            return
        self._json({"ok": True, "hint": "POST /v1/chat/completions"})

    def do_POST(self):
        if not self.path.rstrip("/").endswith("/chat/completions"):
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._json({"error": {"message": "bad json"}}, 400)
            return

        # 鉴权：故意校验，用来测 401 不重试
        auth = self.headers.get("Authorization") or ""
        if auth and "bad" in auth:
            self._json({"error": {"message": "invalid api key"}}, 401)
            return

        # 指定模型名模拟上游 500，用来测降级链与熔断
        if body.get("model") == "always-fail":
            self._json({"error": {"message": "upstream exploded"}}, 500)
            return

        text = _reply(body.get("messages") or [])
        model = body.get("model") or MODEL
        pt = max(1, sum(len(m.get("content", "")) for m in body.get("messages") or []) // 2)
        ct = max(1, len(text) // 2)

        if not body.get("stream"):
            self._json({
                "id": "chatcmpl-mock", "object": "chat.completion",
                "created": int(time.time()), "model": model,
                "choices": [{"index": 0, "message": {"role": "assistant",
                                                     "content": text},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": pt, "completion_tokens": ct,
                          "total_tokens": pt + ct},
            })
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        for i in range(0, len(text), 12):
            chunk = {"id": "chatcmpl-mock", "object": "chat.completion.chunk",
                     "model": model,
                     "choices": [{"index": 0, "delta": {"content": text[i:i + 12]},
                                  "finish_reason": None}]}
            self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode())
            self.wfile.flush()
            time.sleep(0.01)
        done = {"id": "chatcmpl-mock", "object": "chat.completion.chunk",
                "model": model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": pt, "completion_tokens": ct,
                          "total_tokens": pt + ct}}
        self.wfile.write(f"data: {json.dumps(done, ensure_ascii=False)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8099)
    args = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"mock llm on http://127.0.0.1:{args.port}/v1  model={MODEL}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
