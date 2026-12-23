#!/usr/bin/env node
/**
 * Lab 01 — Latency Truth (Node version)
 *
 * Identical in behaviour to bench.py. Same flags, same output, same JSON.
 * Zero dependencies — Node 18+ has fetch and web streams built in.
 *
 *   node mock-server.mjs &
 *   node bench.mjs --base-url http://127.0.0.1:8129/v1 --model mock -n 40 -c 4
 *   node bench.mjs --base-url http://127.0.0.1:8129/v1 --model mock --sweep 1,2,4,8,16
 *
 * Measures the metrics from Inference Engineering ch. 1.4:
 *   TTFT           time to first token           (prefill, compute-bound)
 *   ITL            inter-token latency           (decode, bandwidth-bound)
 *   perceived TPS  tokens/sec/user after token 1 (a LATENCY metric)
 *   total TPS      tokens/sec across the service (a THROUGHPUT metric)
 */

import { writeFileSync, mkdirSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";

// ---------------------------------------------------------------------------
// arg parsing — no library, just walk process.argv
// ---------------------------------------------------------------------------

function parseArgs(argv) {
  const opts = {
    "base-url": null,
    model: null,
    "api-key": process.env.OPENAI_API_KEY ?? null,
    requests: 40,
    concurrency: 4,
    sweep: null,
    "max-tokens": 200,
    temperature: 0.7,
    prompt:
      "Explain the difference between prefill and decode in LLM inference, " +
      "and why they have different hardware bottlenecks.",
    "prompt-file": null,
    timeout: 120,
    label: "",
    "out-dir": "../../benchmarks",

    // --- reasoning-model handling -----------------------------------------
    // Reasoning models ("thinking" models) emit hidden tokens before the
    // visible answer. Providers stream those in delta.reasoning /
    // delta.reasoning_details, NOT delta.content. That makes TTFT ambiguous:
    //
    //   reasoning "on"  + count "no"   -> TTFT = time to first ANSWER token
    //                                     (includes 20s+ of thinking)
    //   reasoning "on"  + count "yes"  -> TTFT = time to first ANY token
    //   reasoning "off"                -> ask the provider not to think at all,
    //                                     so you measure raw serving latency
    //
    // There is no single correct choice. Say which one you used when you
    // publish, because a 20-second gap hides in this decision.
    reasoning: "on",           // "off" sends reasoning:{effort:"none"}
    "count-reasoning": "no",   // "yes" counts thinking tokens toward TTFT/ITL

    // Extra JSON merged into every request body, for server-specific knobs.
    // vLLM ignores `reasoning` above; to stop Qwen3 thinking on vLLM use
    //   --extra-body '{"chat_template_kwargs":{"enable_thinking":false}}'
    "extra-body": null,
  };
  const alias = { n: "requests", c: "concurrency" };

  for (let i = 2; i < argv.length; i++) {
    let key = argv[i];
    if (!key.startsWith("-")) continue;
    key = key.replace(/^--?/, "");
    key = alias[key] ?? key;
    if (!(key in opts)) throw new Error(`unknown flag: ${argv[i]}`);
    const raw = argv[++i];
    opts[key] = typeof opts[key] === "number" ? Number(raw) : raw;
  }

  if (!opts["base-url"] || !opts.model)
    throw new Error("--base-url and --model are required");
  if (opts["prompt-file"]) opts.prompt = readFileSync(opts["prompt-file"], "utf8");
  return opts;
}

// ---------------------------------------------------------------------------
// one request's worth of truth
//
// This is the Python RequestResult dataclass. Everything the harness reports
// is derived from these few fields, so this is the part to read closely.
// ---------------------------------------------------------------------------

class RequestResult {
  constructor() {
    this.ok = false;
    this.start = performance.now();
    this.ttft = null;        // ms from start to first content token
    this.end = null;
    this.tokenTimes = [];    // absolute timestamp per streamed chunk
    this.nChunks = 0;        // streamed chunks that carried text
    this.usageTokens = null; // the server's own count, from the final usage chunk
    this.sawHidden = false;  // hidden reasoning was streamed but not counted
    this.nTokens = 0;        // tokens generated: usageTokens when trustworthy, else nChunks
    this.error = null;
  }

  get total() {
    return this.end === null ? null : this.end - this.start;
  }

  /** Wall time spent generating tokens 2..N. */
  get decodeTime() {
    if (this.end === null || this.ttft === null) return null;
    return this.end - (this.start + this.ttft);
  }

  /**
   * Tokens/sec/user AFTER the first token — the per-user latency metric.
   * Note the (nTokens - 1): the first token belongs to TTFT, not to TPS.
   * Different benchmark tools disagree on this, which is one real reason
   * published numbers don't line up across tools.
   */
  get perceivedTps() {
    const d = this.decodeTime;
    if (d === null || d <= 0 || this.nTokens < 2) return null;
    return ((this.nTokens - 1) / d) * 1000;
  }

  /**
   * Gaps between successive tokens, in ms.
   *
   * Normally one streamed chunk = one token. With speculative decoding the
   * server sends every accepted token of a step in ONE chunk, so counting
   * chunks undercounts tokens and inflates ITL (Lab 05 measured ~2 tokens per
   * chunk with n-gram on code). When the server's usage count says chunks
   * carried several tokens, each gap is divided by the average tokens per gap.
   */
  get itls() {
    const perGap =
      this.nChunks > 1 && this.nTokens > this.nChunks
        ? (this.nTokens - 1) / (this.nChunks - 1)
        : 1;
    const out = [];
    for (let i = 1; i < this.tokenTimes.length; i++)
      out.push((this.tokenTimes[i] - this.tokenTimes[i - 1]) / perGap);
    return out;
  }
}

// ---------------------------------------------------------------------------
// driving the endpoint
// ---------------------------------------------------------------------------

/**
 * Pull the next piece of streamed text out of a chunk.
 * `content` is the visible answer. `reasoning` / `reasoning_details` are the
 * model's hidden thinking, which only counts if you asked for it.
 */
function extractPiece(delta, countReasoning) {
  if (!delta) return null;
  if (delta.content) return delta.content;
  if (!countReasoning) return null;
  if (delta.reasoning) return delta.reasoning;
  const rd = delta.reasoning_details;
  if (Array.isArray(rd) && rd.length) return rd[0]?.text ?? rd[0]?.summary ?? null;
  return null;
}

async function oneRequest(url, headers, payload, timeoutSec, countReasoning = false) {
  const r = new RequestResult();
  const ac = new AbortController();
  const timer = setTimeout(() => ac.abort(), timeoutSec * 1000);

  try {
    const resp = await fetch(url, {
      method: "POST",
      headers,
      body: JSON.stringify(payload),
      signal: ac.signal,
    });

    if (!resp.ok) {
      r.error = `HTTP ${resp.status}: ${(await resp.text()).slice(0, 300)}`;
      r.end = performance.now();
      return r;
    }

    // Server-Sent Events arrive as arbitrary byte chunks, so we buffer and
    // split on newlines ourselves. A single network chunk may hold two events,
    // or half of one.
    const decoder = new TextDecoder();
    let buffer = "";

    outer: for await (const chunk of resp.body) {
      buffer += decoder.decode(chunk, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop();                    // keep the incomplete tail

      for (const line of lines) {
        if (!line.startsWith("data:")) continue;
        const data = line.slice(5).trim();
        if (data === "[DONE]") break outer;

        let parsed;
        try {
          parsed = JSON.parse(data);
        } catch {
          continue;
        }
        // the final chunk (stream_options.include_usage) carries the real token count
        if (parsed?.usage?.completion_tokens != null) r.usageTokens = parsed.usage.completion_tokens;

        const delta = parsed?.choices?.[0]?.delta;
        if (!countReasoning && delta && (delta.reasoning || delta.reasoning_content || delta.reasoning_details?.length))
          r.sawHidden = true;
        const piece = extractPiece(delta, countReasoning);
        if (!piece) continue;

        const now = performance.now();         // <-- the stopwatch read
        if (r.ttft === null) r.ttft = now - r.start;
        r.tokenTimes.push(now);
        r.nChunks++;
      }
    }

    r.end = performance.now();
    // Trust the server's count unless it includes hidden thinking we chose not to count.
    r.nTokens =
      r.usageTokens != null && !r.sawHidden && r.usageTokens >= r.nChunks ? r.usageTokens : r.nChunks;
    r.ok = r.nTokens > 0;
    if (!r.ok && r.error === null) r.error = "stream produced no content tokens";
  } catch (err) {
    r.end = performance.now();
    r.error = `${err.name}: ${err.message}`;
  } finally {
    clearTimeout(timer);
  }
  return r;
}

/**
 * Fire nRequests at the endpoint, keeping `concurrency` in flight.
 * Implemented as a pool of N workers pulling from a shared counter — the
 * JS equivalent of Python's asyncio.Semaphore.
 */
async function runLoad(opts, concurrency) {
  const url = opts["base-url"].replace(/\/+$/, "") + "/chat/completions";
  const headers = { "Content-Type": "application/json" };
  if (opts["api-key"]) headers.Authorization = `Bearer ${opts["api-key"]}`;

  const countReasoning = opts["count-reasoning"] === "yes";

  const payload = {
    model: opts.model,
    messages: [{ role: "user", content: opts.prompt }],
    max_tokens: opts["max-tokens"],
    temperature: opts.temperature,
    stream: true,
    // Ask for the server's own token count in the final chunk. Chunks are not
    // tokens: speculative decoding streams several tokens per chunk.
    stream_options: { include_usage: true },
    // Ask the provider not to think. Only honoured by providers that allow it —
    // some models reason unconditionally.
    ...(opts.reasoning === "off" ? { reasoning: { effort: "none", exclude: true } } : {}),
    ...(opts["extra-body"] ? JSON.parse(opts["extra-body"]) : {}),
  };

  // Warm-up: keep TLS/connection setup out of request #1's numbers.
  await oneRequest(url, headers, { ...payload, max_tokens: 1 }, opts.timeout, countReasoning);

  const results = [];
  let issued = 0;
  const wallStart = performance.now();

  const worker = async () => {
    while (issued < opts.requests) {
      issued++;
      results.push(await oneRequest(url, headers, payload, opts.timeout, countReasoning));
    }
  };
  await Promise.all(Array.from({ length: concurrency }, worker));

  return { results, wall: (performance.now() - wallStart) / 1000 };
}

// ---------------------------------------------------------------------------
// statistics — percentiles, not means
// ---------------------------------------------------------------------------

/** Nearest-rank percentile. Explicit, so there's no interpolation mystery. */
function pct(values, p) {
  if (!values.length) return null;
  const s = [...values].sort((a, b) => a - b);
  const k = Math.min(s.length - 1, Math.max(0, Math.ceil((p / 100) * s.length) - 1));
  return s[k];
}

const round2 = (x) => (x === null ? null : Math.round(x * 100) / 100);

/**
 * `higherIsBetter` matters. For latency, the bad tail is p95/p99.
 * For a throughput metric like perceived TPS, p99 is your BEST-served user
 * and tells you nothing — the bad tail is p1/p5.
 */
function summarize(values, { higherIsBetter = false } = {}) {
  const vals = values.filter((v) => v !== null && Number.isFinite(v));
  if (!vals.length) return null;
  const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
  const base = { n: vals.length, mean: round2(mean), p50: round2(pct(vals, 50)) };
  const tail = higherIsBetter
    ? { p10: round2(pct(vals, 10)), p5: round2(pct(vals, 5)), p1: round2(pct(vals, 1)) }
    : { p90: round2(pct(vals, 90)), p95: round2(pct(vals, 95)), p99: round2(pct(vals, 99)) };
  return {
    ...base,
    ...tail,
    min: round2(Math.min(...vals)),
    max: round2(Math.max(...vals)),
  };
}

function analyze(results, wall, concurrency) {
  const ok = results.filter((r) => r.ok);
  const failed = results.filter((r) => !r.ok);

  const ttfts = ok.map((r) => r.ttft);
  const totals = ok.map((r) => r.total);
  const ptps = ok.map((r) => r.perceivedTps);
  const itls = ok.flatMap((r) => r.itls);
  const outTokens = ok.reduce((a, r) => a + r.nTokens, 0);
  const outChunks = ok.reduce((a, r) => a + r.nChunks, 0);

  const ttftStats = summarize(ttfts);
  const skew =
    ttftStats && ttftStats.p50 ? round2(ttftStats.mean / ttftStats.p50) : null;

  return {
    concurrency,
    requests: results.length,
    succeeded: ok.length,
    failed: failed.length,
    errors: [...new Set(failed.map((r) => r.error).filter(Boolean))].slice(0, 5),
    wall_seconds: round2(wall),
    output_tokens: outTokens,
    output_chunks: outChunks,
    tokens_per_chunk: outChunks > 0 ? round2(outTokens / outChunks) : null,
    ttft_ms: ttftStats,
    total_response_ms: summarize(totals),
    itl_ms: summarize(itls),
    // higher is better -> report the LOW tail, not the high one
    perceived_tps: summarize(ptps, { higherIsBetter: true }),
    total_tps: wall > 0 ? round2(outTokens / wall) : null,
    requests_per_second: wall > 0 ? round2(ok.length / wall) : null,
    ttft_mean_over_p50: skew,

    // ---------------------------------------------------------------------
    // TODO (your exercise): add `ttft_under_target_pct`.
    //
    // Percentiles can't answer "what fraction of requests met our 500ms SLO?"
    // — you only learn that it's somewhere between p50 and p90. Add a
    // --target-ttft-ms flag and report the actual percentage that met it.
    // About five lines. It's the number a product owner actually wants.
    // ---------------------------------------------------------------------
  };
}

// ---------------------------------------------------------------------------
// output
// ---------------------------------------------------------------------------

const pad = (x, w) => String(x ?? "-").padStart(w);
const f1 = (x) => (x === null || x === undefined ? "-" : x.toFixed(1));

function row(label, s, unit) {
  if (!s) return `  ${label.padEnd(22)} (no data)`;
  const keys = "p90" in s ? ["p50", "p90", "p95", "p99"] : ["p50", "p10", "p5", "p1"];
  const cells = keys.map((k) => `${k} ${pad(f1(s[k]), 9)}`).join(" | ");
  return `  ${label.padEnd(22)} ${cells} | mean ${pad(f1(s.mean), 9)}  ${unit}`;
}

function printReport(a, model, baseUrl) {
  const line = "=".repeat(96);
  console.log(`\n${line}`);
  console.log(`  ${model}  @  ${baseUrl}`);
  console.log(
    `  concurrency=${a.concurrency}  requests=${a.requests} ` +
      `(ok ${a.succeeded}, failed ${a.failed})  wall=${a.wall_seconds}s`
  );
  console.log(line);

  console.log("\n  LATENCY  (per user — lower is better)");
  console.log(row("TTFT", a.ttft_ms, "ms"));
  console.log(row("inter-token latency", a.itl_ms, "ms"));
  console.log(row("total response time", a.total_response_ms, "ms"));

  console.log("\n  PER-USER THROUGHPUT  (higher is better — so the tail is p10/p5/p1)");
  console.log(row("perceived TPS", a.perceived_tps, "tok/s/user"));

  console.log("\n  SERVICE THROUGHPUT  (higher is better)");
  console.log(`  ${"total TPS".padEnd(22)} ${pad(f1(a.total_tps), 9)}  tok/s`);
  console.log(`  ${"requests/sec".padEnd(22)} ${pad(f1(a.requests_per_second), 9)}`);

  if (a.ttft_mean_over_p50) {
    const s = a.ttft_mean_over_p50;
    const verdict =
      s > 1.15
        ? "distribution is right-skewed — the mean is hiding the tail"
        : "distribution is fairly tight today";
    console.log(`\n  SKEW   mean TTFT / p50 TTFT = ${s}x   → ${verdict}`);
  }
  if (a.errors.length) {
    console.log("\n  ERRORS");
    for (const e of a.errors) console.log(`    - ${e}`);
  }
  console.log();
}

function printSweep(rows) {
  console.log(`\n${"=".repeat(96)}`);
  console.log("  CONCURRENCY SWEEP — the central trade of ch. 1.2.2");
  console.log("=".repeat(96));
  console.log(
    `  ${pad("conc", 5)} | ${pad("TTFT p50", 9)} | ${pad("TTFT p95", 9)} | ` +
      `${pad("perc TPS p50", 12)} | ${pad("total TPS", 10)} | ${pad("req/s", 7)}`
  );
  console.log("  " + "-".repeat(74));
  for (const a of rows) {
    console.log(
      `  ${pad(a.concurrency, 5)} | ${pad(f1(a.ttft_ms?.p50), 9)} | ` +
        `${pad(f1(a.ttft_ms?.p95), 9)} | ${pad(f1(a.perceived_tps?.p50), 12)} | ` +
        `${pad(f1(a.total_tps), 10)} | ${pad(f1(a.requests_per_second), 7)}`
    );
  }
  console.log("\n  Read it this way: as concurrency rises, per-user latency gets WORSE while");
  console.log("  service throughput gets BETTER. There is no setting that wins both columns.");
  console.log("  Where you sit on this curve is a product decision, not a technical one.\n");
}

// ---------------------------------------------------------------------------

async function main() {
  const opts = parseArgs(process.argv);
  const levels = opts.sweep
    ? opts.sweep.split(",").map(Number)
    : [opts.concurrency];

  const rows = [];
  for (const c of levels) {
    const { results, wall } = await runLoad(opts, c);
    const a = analyze(results, wall, c);
    rows.push(a);
    if (opts.sweep)
      console.log(
        `  ...concurrency ${c} done (${a.succeeded}/${a.requests} ok, ${a.wall_seconds}s)`
      );
    else printReport(a, opts.model, opts["base-url"]);
  }
  if (opts.sweep) printSweep(rows);

  const stamp = new Date().toISOString().replace(/[-:]/g, "").replace(/\.\d+Z$/, "Z");
  const tag = opts.label ? `-${opts.label}` : "";
  const outDir = opts["out-dir"];
  mkdirSync(outDir, { recursive: true });
  const out = join(outDir, `lab01${tag}-${opts.model.replace(/\//g, "_")}-${stamp}.json`);
  writeFileSync(
    out,
    JSON.stringify(
      {
        lab: "01-latency-truth",
        runner: "node",
        timestamp_utc: stamp,
        endpoint: opts["base-url"],
        model: opts.model,
        config: {
          requests_per_level: opts.requests,
          max_tokens: opts["max-tokens"],
          temperature: opts.temperature,
          prompt: opts.prompt,
        },
        results: rows,
      },
      null,
      2
    )
  );
  console.log(`  saved → ${out}\n`);
}

main().catch((err) => {
  console.error(err.message);
  process.exit(1);
});
