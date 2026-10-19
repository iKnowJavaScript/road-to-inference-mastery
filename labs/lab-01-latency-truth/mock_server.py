#!/usr/bin/env python3
"""
A deliberately imperfect OpenAI-compatible streaming endpoint.

Purpose: let you develop and understand the harness at zero cost, and — more
importantly — let you SEE a right-skewed latency distribution on demand.

It fakes the two phases of LLM inference:
  * prefill  → a TTFT that scales with prompt length, plus a slow tail
  * decode   → a steady inter-token latency that DEGRADES as concurrency rises,
               which is what real continuous batching actually does to you

    python mock_server.py --port 8129 --tail-rate 0.08

Stdlib only. This is a teaching prop, not a server.
"""

from __future__ import annotations

import argparse
import json
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CFG = {
    "base_ttft_ms": 90.0,       # fixed prefill overhead
    "ttft_per_1k_prompt_ms": 45.0,
    "base_itl_ms": 11.0,        # ~90 tok/s/user when idle
    "itl_jitter_ms": 2.5,
    "tail_rate": 0.08,          # fraction of requests that hit a slow path
    "tail_ms": 1400.0,          # how slow that path is
    "contention_itl_ms": 1.8,   # added ITL per concurrent in-flight request
}

_inflight = 0
_lock = threading.Lock()

WORDS = ("prefill decode attention kernel batch cache quantize speculate "
         "latency throughput bandwidth memory tensor parallel token").split()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):  # silence
        pass

    def do_POST(self):  # noqa: N802
        if not self.path.rstrip("/").endswith("/chat/completions"):
            self.send_error(404)
            return

        length = int(self.headers.get("Content-Length", 0))
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self.send_error(400)
            return

        max_tokens = int(body.get("max_tokens") or 128)
        model = body.get("model", "mock")
        prompt = "".join(m.get("content", "") for m in body.get("messages", []))
        prompt_tokens = max(1, len(prompt) // 4)

        global _inflight
        with _lock:
            _inflight += 1
            concurrent = _inflight
        try:
            self._stream(model, prompt_tokens, max_tokens, concurrent)
        finally:
            with _lock:
                _inflight -= 1

    def _stream(self, model: str, prompt_tokens: int, max_tokens: int, concurrent: int):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        # ---- prefill: compute-bound, scales with prompt length ----
        ttft = (CFG["base_ttft_ms"]
                + CFG["ttft_per_1k_prompt_ms"] * prompt_tokens / 1000.0
                + CFG["contention_itl_ms"] * (concurrent - 1) * 3)
        if random.random() < CFG["tail_rate"]:
            ttft += CFG["tail_ms"] * random.uniform(0.6, 1.4)
        time.sleep(ttft / 1000.0)

        # ---- decode: bandwidth-bound, degraded by batch neighbours ----
        itl_base = CFG["base_itl_ms"] + CFG["contention_itl_ms"] * (concurrent - 1)
        try:
            for i in range(max_tokens):
                if i:
                    time.sleep(max(0.0, random.gauss(itl_base, CFG["itl_jitter_ms"])) / 1000.0)
                self._send_chunk(model, random.choice(WORDS) + " ")
            self._send_chunk(model, None, finish="length")
            self._raw(b"data: [DONE]\n\n")
            self._raw(b"")  # terminating chunk
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_chunk(self, model: str, content: str | None, finish=None):
        delta = {} if content is None else {"content": content}
        payload = {
            "id": "chatcmpl-mock", "object": "chat.completion.chunk",
            "created": int(time.time()), "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        self._raw(f"data: {json.dumps(payload)}\n\n".encode())

    def _raw(self, payload: bytes):
        self.wfile.write(f"{len(payload):X}\r\n".encode())
        self.wfile.write(payload + b"\r\n")
        self.wfile.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8129)
    ap.add_argument("--tail-rate", type=float, default=CFG["tail_rate"],
                    help="fraction of requests that take the slow path (try 0.0 vs 0.2)")
    ap.add_argument("--base-itl-ms", type=float, default=CFG["base_itl_ms"])
    args = ap.parse_args()
    CFG["tail_rate"] = args.tail_rate
    CFG["base_itl_ms"] = args.base_itl_ms

    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    srv.daemon_threads = True
    print(f"mock inference endpoint → http://127.0.0.1:{args.port}/v1 "
          f"(tail_rate={CFG['tail_rate']}, base_itl={CFG['base_itl_ms']}ms)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
