#!/usr/bin/env python3
"""
Lab 01 — Latency Truth.

A latency harness for any OpenAI-compatible streaming endpoint.
Measures the metrics defined in Inference Engineering ch. 1.4:

  TTFT          time to first token          (prefill, compute-bound)
  ITL           inter-token latency          (decode, bandwidth-bound)
  perceived TPS tokens/sec/user after token 1 (a LATENCY metric)
  total TPS     tokens/sec across the service (a THROUGHPUT metric)

...and reports them as percentiles, because the distribution is right-skewed
and the mean lies to you.

Usage
-----
    # zero-cost dry run against the bundled mock
    python mock_server.py &
    python bench.py --base-url http://localhost:8129/v1 --model mock -n 60 -c 4

    # a real endpoint
    export OPENAI_API_KEY=sk-...
    python bench.py --base-url https://api.openai.com/v1 --model gpt-4o-mini -n 40 -c 4

    # the money shot: watch latency and throughput trade against each other
    python bench.py --base-url http://localhost:8129/v1 --model mock --sweep 1,2,4,8,16
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import statistics
import sys
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path

try:
    import httpx
except ImportError:  # pragma: no cover
    sys.exit("pip install httpx   (see requirements.txt)")


# --------------------------------------------------------------------------
# one request's worth of truth
# --------------------------------------------------------------------------

@dataclass
class RequestResult:
    ok: bool
    start: float
    ttft: float | None = None          # seconds
    end: float | None = None
    token_times: list[float] = field(default_factory=list)  # absolute, per chunk
    n_tokens: int = 0
    error: str | None = None

    @property
    def total(self) -> float | None:
        return None if self.end is None else self.end - self.start

    @property
    def decode_time(self) -> float | None:
        """Wall time spent generating tokens 2..N."""
        if self.end is None or self.ttft is None:
            return None
        return self.end - (self.start + self.ttft)

    @property
    def perceived_tps(self) -> float | None:
        """Tokens/sec/user after the first token. The per-user latency metric."""
        d = self.decode_time
        if d is None or d <= 0 or self.n_tokens < 2:
            return None
        return (self.n_tokens - 1) / d

    @property
    def itls(self) -> list[float]:
        """Gaps between successive token chunks, in seconds."""
        t = self.token_times
        return [b - a for a, b in zip(t, t[1:])]


# --------------------------------------------------------------------------
# driving the endpoint
# --------------------------------------------------------------------------

async def one_request(
    client: httpx.AsyncClient,
    url: str,
    headers: dict,
    payload: dict,
) -> RequestResult:
    start = time.perf_counter()
    r = RequestResult(ok=False, start=start)
    try:
        async with client.stream("POST", url, headers=headers, json=payload) as resp:
            if resp.status_code != 200:
                body = (await resp.aread()).decode("utf-8", "replace")[:300]
                r.error = f"HTTP {resp.status_code}: {body}"
                r.end = time.perf_counter()
                return r
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                piece = delta.get("content")
                if not piece:
                    continue
                now = time.perf_counter()
                if r.ttft is None:
                    r.ttft = now - start
                r.token_times.append(now)
                r.n_tokens += 1
        r.end = time.perf_counter()
        r.ok = r.n_tokens > 0
        if not r.ok and r.error is None:
            r.error = "stream produced no content tokens"
    except Exception as exc:  # noqa: BLE001 — a failed request is a data point
        r.end = time.perf_counter()
        r.error = f"{type(exc).__name__}: {exc}"
    return r


async def run_load(
    base_url: str,
    model: str,
    api_key: str | None,
    prompt: str,
    n_requests: int,
    concurrency: int,
    max_tokens: int,
    temperature: float,
    timeout: float,
) -> tuple[list[RequestResult], float]:
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
    }

    sem = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(max_connections=concurrency + 4,
                          max_keepalive_connections=concurrency + 4)

    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        async def guarded() -> RequestResult:
            async with sem:
                return await one_request(client, url, headers, payload)

        # warm the connection pool so request #1 isn't paying for TLS setup
        await one_request(client, url, headers, {**payload, "max_tokens": 1})

        wall_start = time.perf_counter()
        results = await asyncio.gather(*(guarded() for _ in range(n_requests)))
        wall = time.perf_counter() - wall_start

    return list(results), wall


# --------------------------------------------------------------------------
# statistics — percentiles, not means
# --------------------------------------------------------------------------

def pct(values: list[float], p: float) -> float | None:
    """Nearest-rank percentile. Explicit, so there's no interpolation mystery."""
    if not values:
        return None
    s = sorted(values)
    k = max(0, min(len(s) - 1, math.ceil(p / 100 * len(s)) - 1))
    return s[k]


def summarize(values: list[float], scale: float = 1.0) -> dict:
    vals = [v * scale for v in values if v is not None]
    if not vals:
        return {}
    return {
        "n": len(vals),
        "mean": round(statistics.fmean(vals), 2),
        "p50": round(pct(vals, 50), 2),
        "p90": round(pct(vals, 90), 2),
        "p95": round(pct(vals, 95), 2),
        "p99": round(pct(vals, 99), 2),
        "min": round(min(vals), 2),
        "max": round(max(vals), 2),
    }


def analyze(results: list[RequestResult], wall: float, concurrency: int) -> dict:
    ok = [r for r in results if r.ok]
    failed = [r for r in results if not r.ok]

    ttfts = [r.ttft for r in ok if r.ttft is not None]
    totals = [r.total for r in ok if r.total is not None]
    ptps = [r.perceived_tps for r in ok if r.perceived_tps is not None]
    itls = [x for r in ok for x in r.itls]
    out_tokens = sum(r.n_tokens for r in ok)

    ttft_stats = summarize(ttfts, 1000)   # ms
    total_stats = summarize(totals, 1000)  # ms

    skew = None
    if ttft_stats and ttft_stats.get("p50"):
        skew = round(ttft_stats["mean"] / ttft_stats["p50"], 2)

    return {
        "concurrency": concurrency,
        "requests": len(results),
        "succeeded": len(ok),
        "failed": len(failed),
        "errors": sorted({r.error for r in failed if r.error})[:5],
        "wall_seconds": round(wall, 2),
        "output_tokens": out_tokens,
        "ttft_ms": ttft_stats,
        "total_response_ms": total_stats,
        "itl_ms": summarize(itls, 1000),
        "perceived_tps": summarize(ptps),
        # THROUGHPUT metrics — these move opposite to the latency ones
        "total_tps": round(out_tokens / wall, 2) if wall > 0 else None,
        "requests_per_second": round(len(ok) / wall, 3) if wall > 0 else None,
        # the mean/p50 gap: proof the distribution is right-skewed
        "ttft_mean_over_p50": skew,
    }


# --------------------------------------------------------------------------
# output
# --------------------------------------------------------------------------

def fmt_row(label: str, s: dict, unit: str) -> str:
    if not s:
        return f"  {label:<22} (no data)"
    return (f"  {label:<22} p50 {s['p50']:>9,.1f} | p90 {s['p90']:>9,.1f} | "
            f"p95 {s['p95']:>9,.1f} | p99 {s['p99']:>9,.1f} | mean {s['mean']:>9,.1f}  {unit}")


def print_report(a: dict, model: str, base_url: str) -> None:
    print()
    print("=" * 96)
    print(f"  {model}  @  {base_url}")
    print(f"  concurrency={a['concurrency']}  requests={a['requests']} "
          f"(ok {a['succeeded']}, failed {a['failed']})  wall={a['wall_seconds']}s")
    print("=" * 96)
    print("\n  LATENCY  (per user — lower is better)")
    print(fmt_row("TTFT", a["ttft_ms"], "ms"))
    print(fmt_row("inter-token latency", a["itl_ms"], "ms"))
    print(fmt_row("total response time", a["total_response_ms"], "ms"))
    p = a["perceived_tps"]
    if p:
        print(f"  {'perceived TPS':<22} p50 {p['p50']:>9,.1f} | p90 {p['p90']:>9,.1f} | "
              f"p95 {p['p95']:>9,.1f} | p99 {p['p99']:>9,.1f} | mean {p['mean']:>9,.1f}  tok/s/user")

    print("\n  THROUGHPUT  (whole service — higher is better)")
    print(f"  {'total TPS':<22} {a['total_tps']:>9,.1f}  tok/s")
    print(f"  {'requests/sec':<22} {a['requests_per_second']:>9,.3f}")

    if a["ttft_mean_over_p50"]:
        skew = a["ttft_mean_over_p50"]
        verdict = ("distribution is right-skewed — the mean is hiding the tail"
                   if skew > 1.15 else "distribution is fairly tight today")
        print(f"\n  SKEW   mean TTFT / p50 TTFT = {skew}x   → {verdict}")
    if a["errors"]:
        print("\n  ERRORS")
        for e in a["errors"]:
            print(f"    - {e}")
    print()


def print_sweep(rows: list[dict]) -> None:
    print()
    print("=" * 96)
    print("  CONCURRENCY SWEEP — the central trade of ch. 1.2.2")
    print("=" * 96)
    print(f"  {'conc':>5} | {'TTFT p50':>9} | {'TTFT p95':>9} | {'perc TPS p50':>12} | "
          f"{'total TPS':>10} | {'req/s':>7}")
    print("  " + "-" * 74)
    for a in rows:
        t = a["ttft_ms"] or {}
        p = a["perceived_tps"] or {}
        print(f"  {a['concurrency']:>5} | {t.get('p50', 0):>9,.1f} | {t.get('p95', 0):>9,.1f} | "
              f"{p.get('p50', 0):>12,.1f} | {a['total_tps'] or 0:>10,.1f} | "
              f"{a['requests_per_second'] or 0:>7,.2f}")
    print()
    print("  Read it this way: as concurrency rises, per-user latency gets WORSE while")
    print("  service throughput gets BETTER. There is no setting that wins both columns.")
    print("  Where you sit on this curve is a product decision, not a technical one.")
    print()


# --------------------------------------------------------------------------

DEFAULT_PROMPT = (
    "Explain the difference between prefill and decode in LLM inference, "
    "and why they have different hardware bottlenecks."
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Lab 01 — latency harness")
    ap.add_argument("--base-url", required=True, help="e.g. http://localhost:8000/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY"))
    ap.add_argument("-n", "--requests", type=int, default=40)
    ap.add_argument("-c", "--concurrency", type=int, default=4)
    ap.add_argument("--sweep", help="comma list of concurrencies, e.g. 1,2,4,8,16")
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--prompt-file")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--label", default="", help="tag for the output filename")
    ap.add_argument("--out-dir", default="../../benchmarks")
    args = ap.parse_args()

    prompt = Path(args.prompt_file).read_text() if args.prompt_file else args.prompt
    concurrencies = ([int(x) for x in args.sweep.split(",")] if args.sweep
                     else [args.concurrency])

    rows = []
    for c in concurrencies:
        results, wall = asyncio.run(run_load(
            base_url=args.base_url, model=args.model, api_key=args.api_key,
            prompt=prompt, n_requests=args.requests, concurrency=c,
            max_tokens=args.max_tokens, temperature=args.temperature,
            timeout=args.timeout,
        ))
        a = analyze(results, wall, c)
        rows.append(a)
        if not args.sweep:
            print_report(a, args.model, args.base_url)
        else:
            print(f"  ...concurrency {c} done "
                  f"({a['succeeded']}/{a['requests']} ok, {a['wall_seconds']}s)")

    if args.sweep:
        print_sweep(rows)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    tag = f"-{args.label}" if args.label else ""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"lab01{tag}-{args.model.replace('/', '_')}-{stamp}.json"
    out.write_text(json.dumps({
        "lab": "01-latency-truth",
        "timestamp_utc": stamp,
        "endpoint": args.base_url,
        "model": args.model,
        "config": {
            "requests_per_level": args.requests,
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "prompt": prompt,
        },
        "results": rows,
    }, indent=2))
    print(f"  saved → {out}\n")


if __name__ == "__main__":
    main()
