#!/usr/bin/env node
/**
 * Lab 04 — watch the server, not just the client.
 *
 * Polls a vLLM server's /metrics endpoint while a load test runs, so you can
 * finally see what the client cannot: how deep the queue is, how full the KV
 * cache is, and what the server thinks its own latency was.
 *
 *   # terminal 1
 *   node watch-metrics.mjs --url http://localhost:8000 --interval 500 --out run1.json
 *   # terminal 2
 *   node ../lab-01-latency-truth/bench.mjs --base-url http://localhost:8000/v1 \
 *        --model <served-name> -n 400 -c 32 --max-tokens 200
 *   # then Ctrl-C terminal 1 for the summary
 *
 * Zero dependencies, Node 18+.
 *
 * WHY THIS LAB EXISTS: with a shared API you cannot tell "the GPU was busy
 * computing" from "I sat in a queue" — both look like time before the first
 * token. That ambiguity is what made the OpenRouter qwen3 run so confusing.
 * These are the numbers that resolve it.
 */

import { writeFileSync } from "node:fs";

const args = {};
for (let i = 2; i < process.argv.length; i += 2)
  args[process.argv[i].replace(/^--/, "")] = process.argv[i + 1];

const URL_BASE = (args.url ?? "http://localhost:8000").replace(/\/+$/, "");
const INTERVAL = Number(args.interval ?? 500);
const OUT = args.out ?? null;

// ---------------------------------------------------------------------------
// Prometheus text format parser.
//
// Lines look like:
//   vllm:num_requests_running{model_name="x"} 12.0
//   vllm:time_to_first_token_seconds_sum{model_name="x"} 41.2
//   vllm:time_to_first_token_seconds_bucket{le="0.1",model_name="x"} 93.0
// Comments start with #. We ignore labels entirely and sum across them, which
// is correct here because we serve one model per server.
// ---------------------------------------------------------------------------

function parsePrometheus(text) {
  const out = {};             // name -> number (summed across label sets)
  const buckets = {};         // histogram name -> [{le, count}]
  for (const line of text.split("\n")) {
    if (!line || line.startsWith("#")) continue;
    const m = line.match(/^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+(\S+)$/);
    if (!m) continue;
    const [, name, labels, raw] = m;
    const v = Number(raw);
    if (!Number.isFinite(v)) continue;

    if (name.endsWith("_bucket")) {
      const le = labels?.match(/le="([^"]+)"/)?.[1];
      if (le === undefined) continue;
      const base = name.replace(/_bucket$/, "");
      (buckets[base] ??= []).push({ le: Number(le), count: v });
      continue;
    }
    out[name] = (out[name] ?? 0) + v;
  }
  // merge bucket counts that share an le across label sets
  for (const [base, rows] of Object.entries(buckets)) {
    const byLe = new Map();
    for (const { le, count } of rows) byLe.set(le, (byLe.get(le) ?? 0) + count);
    buckets[base] = [...byLe.entries()].map(([le, count]) => ({ le, count }))
      .sort((a, b) => a.le - b.le);
  }
  return { gauges: out, buckets };
}

/**
 * Percentile from cumulative histogram buckets, by linear interpolation
 * inside the bucket that contains it. This is how Prometheus does it, and it
 * is only as good as the bucket boundaries — treat it as approximate.
 */
function histPercentile(rows, p) {
  if (!rows?.length) return null;
  const total = rows[rows.length - 1].count;
  if (!total) return null;
  const target = (p / 100) * total;
  let prevLe = 0, prevCount = 0;
  for (const { le, count } of rows) {
    if (count >= target) {
      if (!Number.isFinite(le)) return prevLe;          // +Inf bucket
      const span = count - prevCount;
      if (span <= 0) return le;
      return prevLe + ((target - prevCount) / span) * (le - prevLe);
    }
    prevLe = le; prevCount = count;
  }
  return null;
}

const G = (g, ...names) => {
  for (const n of names) if (g[n] !== undefined) return g[n];
  return null;
};

// ---------------------------------------------------------------------------

const samples = [];
let stopping = false;

async function sample() {
  const r = await fetch(`${URL_BASE}/metrics`);
  if (!r.ok) throw new Error(`GET /metrics -> HTTP ${r.status}`);
  const { gauges, buckets } = parsePrometheus(await r.text());

  const ttft = buckets["vllm:time_to_first_token_seconds"];
  const itl = buckets["vllm:inter_token_latency_seconds"]
           ?? buckets["vllm:time_per_output_token_seconds"];

  // Counters are exposed with a _total suffix in newer vLLM; accept both.
  const hits = G(gauges, "vllm:prefix_cache_hits_total", "vllm:prefix_cache_hits");
  const queries = G(gauges, "vllm:prefix_cache_queries_total", "vllm:prefix_cache_queries");

  return {
    t: Date.now(),
    running: G(gauges, "vllm:num_requests_running"),
    waiting: G(gauges, "vllm:num_requests_waiting"),
    kv_pct: G(gauges, "vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"),
    prefix_hit_rate: hits !== null && queries ? hits / queries : null,
    ttft_sum: G(gauges, "vllm:time_to_first_token_seconds_sum"),
    ttft_count: G(gauges, "vllm:time_to_first_token_seconds_count"),
    ttft_p50: histPercentile(ttft, 50),
    ttft_p95: histPercentile(ttft, 95),
    ttft_p99: histPercentile(ttft, 99),
    itl_p50: histPercentile(itl, 50),
  };
}

const n = (x, dp = 1) => (x === null || x === undefined ? "  —  " : x.toFixed(dp));

function summary() {
  if (!samples.length) return console.log("\n  no samples collected\n");
  const peak = (k) => Math.max(...samples.map((s) => s[k] ?? 0));
  const last = samples[samples.length - 1];
  const first = samples[0];

  // Server-side mean TTFT over just this run, from the counter deltas.
  const dSum = (last.ttft_sum ?? 0) - (first.ttft_sum ?? 0);
  const dCount = (last.ttft_count ?? 0) - (first.ttft_count ?? 0);
  const meanTtft = dCount > 0 ? (dSum / dCount) * 1000 : null;

  console.log(`\n${"═".repeat(78)}`);
  console.log(`  SERVER-SIDE VIEW   ${samples.length} samples over ${((last.t - first.t) / 1000).toFixed(1)}s`);
  console.log("═".repeat(78));
  console.log(`  peak requests RUNNING (in a batch)   ${n(peak("running"), 0)}`);
  console.log(`  peak requests WAITING (in queue)     ${n(peak("waiting"), 0)}`);
  console.log(`  peak KV cache usage                  ${n((peak("kv_pct") ?? 0) * 100)} %`);
  if (last.prefix_hit_rate !== null)
    console.log(`  prefix cache hit rate (cumulative)   ${n(last.prefix_hit_rate * 100)} %`);
  console.log(`\n  requests completed this run          ${n(dCount, 0)}`);
  console.log(`  server-side mean TTFT                ${n(meanTtft)} ms`);
  console.log(`  server-side TTFT p50 / p95 / p99     ${n((last.ttft_p50 ?? 0) * 1000)} / ` +
              `${n((last.ttft_p95 ?? 0) * 1000)} / ${n((last.ttft_p99 ?? 0) * 1000)} ms`);
  console.log(`  server-side ITL p50                  ${n((last.itl_p50 ?? 0) * 1000)} ms`);

  console.log(`
  WHAT TO DO WITH THIS
  ────────────────────
  1. peak WAITING > 0 means requests queued. Whatever that costs is in your
     client-measured TTFT and is NOT the GPU computing. This is the number you
     could not get from a shared API.
  2. peak KV cache usage is the Lab 03 prediction under test. If it pins at
     ~100% while 'running' sits well below your --max-num-seqs, the cache is
     your binding constraint, exactly as predicted — not compute, not bandwidth.
  3. client TTFT minus server TTFT is your network + HTTP overhead. Run the
     harness from the same box and from your laptop; the gap is the tax.
`);
  if (OUT) {
    writeFileSync(OUT, JSON.stringify({ url: URL_BASE, samples }, null, 2));
    console.log(`  saved ${samples.length} samples → ${OUT}\n`);
  }
}

process.on("SIGINT", () => { stopping = true; });
// SIGTERM too: scripts that run this in the background stop it with `kill`
process.on("SIGTERM", () => { stopping = true; });

(async () => {
  console.log(`polling ${URL_BASE}/metrics every ${INTERVAL}ms — Ctrl-C for the summary`);
  console.log(`\n  ${"time".padEnd(9)}${"running".padStart(9)}${"waiting".padStart(9)}${"KV %".padStart(8)}`);
  const t0 = Date.now();
  while (!stopping) {
    try {
      const s = await sample();
      samples.push(s);
      process.stdout.write(
        `\r  ${((Date.now() - t0) / 1000).toFixed(1).padEnd(9)}` +
        `${n(s.running, 0).padStart(9)}${n(s.waiting, 0).padStart(9)}` +
        `${n((s.kv_pct ?? 0) * 100).padStart(8)}`
      );
    } catch (e) {
      process.stdout.write(`\r  ${e.message.padEnd(60)}`);
    }
    await new Promise((r) => setTimeout(r, INTERVAL));
  }
  summary();
})();
