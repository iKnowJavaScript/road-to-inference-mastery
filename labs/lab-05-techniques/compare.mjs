#!/usr/bin/env node
/**
 * Lab 05 — tabulate the A/B results and compute deltas against a baseline.
 *
 *   node compare.mjs lab05-                   # all lab05 runs
 *   node compare.mjs lab05- --base baseline   # pick which run is the control
 *
 * Reads the JSON files bench.mjs wrote. Zero dependencies.
 */

import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";

const DIR = process.env.BENCH_DIR ?? "../../benchmarks";
const filter = process.argv[2] ?? "lab05-";
const baseName = (process.argv.includes("--base")
  ? process.argv[process.argv.indexOf("--base") + 1]
  : "baseline");

const LOGDIR = process.env.LOGDIR ?? "./logs";

// Runs recorded before bench.mjs read the server's usage count counted streamed CHUNKS as
// tokens. vLLM sometimes packs 2 tokens into one chunk (0.2-2.6% undercount in Lab 05), and
// under speculative decoding a chunk carries every accepted token (~2x on code). If the
// server's own counter (saved by run-ab.sh) is higher, scale EVERY run by its ratio, so all
// rows are counted the same way.
function chunkCorrection(name, run, r) {
  if (r.output_chunks != null) return 1;          // new bench: already counts real tokens
  const f = join(LOGDIR, `${name}.metrics.txt`);
  if (!existsSync(f) || !r.output_tokens) return 1;
  const m = readFileSync(f, "utf8").match(/^vllm:generation_tokens_total\{[^}]*\} ([0-9.e+]+)/m);
  if (!m) return 1;
  const warmup = 1;                               // bench sends one 1-token warm-up request
  const ratio = (Number(m[1]) - warmup) / r.output_tokens;
  return ratio > 1 ? ratio : 1;
}

const rows = [];
for (const f of readdirSync(DIR).filter((f) => f.includes(filter) && f.endsWith(".json")).sort()) {
  const run = JSON.parse(readFileSync(join(DIR, f), "utf8"));
  // label looks like "lab05-<config>"; the filename carries it
  const label = f.match(new RegExp(`${filter}([a-z0-9_]+)`))?.[1] ?? f;
  for (const r of run.results) {
    const k = chunkCorrection(label, run, r);
    rows.push({
      name: label + (k > 1.05 ? "*" : ""),
      k,
      conc: r.concurrency,
      ttft50: r.ttft_ms?.p50,
      ttft95: r.ttft_ms?.p95,
      itl50: r.itl_ms?.p50 != null ? r.itl_ms.p50 / k : null,
      tps50: r.perceived_tps?.p50 != null ? r.perceived_tps.p50 * k : null,
      total: r.total_tps != null ? r.total_tps * k : null,
      ok: r.succeeded,
      file: f,
    });
  }
}

if (!rows.length) {
  console.error(`no files matching "${filter}" in ${DIR}`);
  process.exit(1);
}

const base = rows.find((r) => r.name === baseName) ?? rows[0];

// A delta only means something against a control with the SAME prompt and load.
const CONTROL_FOR = { ngram_code: "code_baseline", chunked_prefill: "long_baseline" };
const CONTROLS = new Set([base.name, ...Object.values(CONTROL_FOR)]);
const NO_DELTA = new Set(["kv_wall"]); // different load on purpose: read its server peaks instead
const f1 = (x) => (x === null || x === undefined ? "—" : x.toFixed(1));
const pct = (now, was) =>
  now == null || was == null || !was ? "   —  " :
  `${now > was ? "+" : ""}${(((now - was) / was) * 100).toFixed(0)}%`.padStart(6);

const W = Math.max(16, ...rows.map((r) => r.name.length + 1));
const line = "─".repeat(W + 62);

console.log(`\n  control: ${base.name}\n`);
console.log("  " + "GPU CONFIG".padEnd(W) +
  ["TTFT p50", "TTFT p95", "ITL p50", "TPS/user", "total TPS"].map((h) => h.padStart(11)).join(""));
console.log("  " + line);
for (const r of rows) {
  console.log("  " + r.name.padEnd(W) +
    [f1(r.ttft50), f1(r.ttft95), f1(r.itl50), f1(r.tps50), f1(r.total)]
      .map((v) => v.padStart(11)).join(""));
}
console.log("  " + line);
console.log("  " + "Δ vs control".padEnd(W) + "");
for (const r of rows) {
  if (CONTROLS.has(r.name) || NO_DELTA.has(r.name.replace("*", ""))) continue;
  const c = rows.find((x) => x.name === CONTROL_FOR[r.name.replace("*", "")]) ?? base;
  console.log("  " + ("  " + r.name).padEnd(W) +
    [pct(r.ttft50, c.ttft50), pct(r.ttft95, c.ttft95), pct(r.itl50, c.itl50),
     pct(r.tps50, c.tps50), pct(r.total, c.total)]
      .map((v) => v.padStart(11)).join("") + `   vs ${c.name}`);
}
const corrected = rows.filter((x) => x.k > 1);
if (corrected.length) {
  const small = corrected.filter((x) => x.k <= 1.05).map((x) => x.k);
  if (small.length)
    console.log(`  token counts corrected from the server's counter on ${small.length} runs ` +
      `(×${Math.min(...small).toFixed(3)}–×${Math.max(...small).toFixed(3)}: vLLM sometimes sends 2 tokens per chunk)`);
  for (const r of corrected.filter((x) => x.k > 1.05))
    console.log(`  * ${r.name.replace("*", "")}: corrected ×${r.k.toFixed(2)} (speculation sends accepted tokens in one chunk)`);
}
if (rows.some((r) => NO_DELTA.has(r.name)))
  console.log("  " + "  kv_wall".padEnd(W) + "  no delta: read running / waiting / KV peaks in logs/kv_wall.watch.txt");

console.log(`
  READING IT
  ──────────
  TTFT and ITL: lower is better, so a NEGATIVE delta is a win.
  TPS columns:  higher is better, so a POSITIVE delta is a win.

  What the book predicts, so you can check rather than admire:
    fp8              30-50% better, NOT 2x. And it is the only lossy one —
                     no quality check, no claim.
    prefix_cache     big TTFT win, no ITL change. It skips prefill, not decode.
    ngram_code       ITL/TPS win, TTFT unchanged. Speculation cannot touch prefill.
    ngram_prose      close to nothing. That contrast IS the finding (5.2.4).
    chunked_prefill  smaller chunks: TTFT p50 a bit worse, ITL steadier for everyone else.

  Any technique whose delta lands in the wrong column is telling you something
  about your configuration, not about the technique.
`);

// $/M tokens, if a rate is supplied
const rate = Number(process.env.RATE_USD_HR ?? 0);
if (rate > 0) {
  console.log(`  COST at $${rate}/GPU-hour\n`);
  const sorted = [...rows].sort((a, b) => (b.total ?? 0) - (a.total ?? 0));
  for (const r of sorted) {
    if (!r.total) continue;
    const perM = (rate / 3600 / r.total) * 1e6;
    console.log(`    ${r.name.padEnd(W)} ${r.total.toFixed(0).padStart(7)} tok/s   $${perM.toFixed(3)}/M`);
  }
  console.log();
}
