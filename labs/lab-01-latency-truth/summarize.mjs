#!/usr/bin/env node
/**
 * Read every lab01-*.json in the benchmarks folder and print one comparison table.
 *
 *   node summarize.mjs                    # all runs
 *   node summarize.mjs or-                # only runs whose filename contains "or-"
 *
 * The harness writes one JSON per run. This reads them back so you can compare
 * models, providers, or before/after an optimization without eyeballing scrollback.
 */

import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";

const DIR = process.env.BENCH_DIR ?? "../../benchmarks";
const filter = process.argv[2] ?? "";

const files = readdirSync(DIR)
  .filter((f) => f.startsWith("lab01") && f.endsWith(".json") && f.includes(filter))
  .sort();

if (!files.length) {
  console.error(`no matching lab01-*.json in ${DIR}`);
  process.exit(1);
}

const rows = [];
for (const f of files) {
  const run = JSON.parse(readFileSync(join(DIR, f), "utf8"));
  for (const r of run.results) {
    rows.push({
      model: run.model,
      conc: r.concurrency,
      n: r.succeeded,
      ttft50: r.ttft_ms?.p50,
      ttft95: r.ttft_ms?.p95,
      ttft99: r.ttft_ms?.p99,
      itl50: r.itl_ms?.p50,
      tps50: r.perceived_tps?.p50,
      tpsWorst: r.perceived_tps?.p5 ?? r.perceived_tps?.p1,
      totalTps: r.total_tps,
      skew: r.ttft_mean_over_p50,
      file: f,
    });
  }
}

const w = Math.min(38, Math.max(12, ...rows.map((r) => r.model.length)));
const f1 = (x) => (x === null || x === undefined ? "-" : x.toFixed(1));
const p = (x, n) => String(x).padStart(n);

console.log();
console.log("=".repeat(w + 76));
console.log(`  ${"model".padEnd(w)} ${p("conc", 5)} ${p("n", 5)} ${p("TTFT p50", 9)} ` +
            `${p("TTFT p95", 9)} ${p("ITL p50", 8)} ${p("TPS p50", 8)} ${p("TPS worst", 10)} ${p("skew", 6)}`);
console.log("=".repeat(w + 76));

for (const r of rows) {
  const name = r.model.length > w ? r.model.slice(0, w - 1) + "…" : r.model;
  console.log(
    `  ${name.padEnd(w)} ${p(r.conc, 5)} ${p(r.n, 5)} ${p(f1(r.ttft50), 9)} ` +
      `${p(f1(r.ttft95), 9)} ${p(f1(r.itl50), 8)} ${p(f1(r.tps50), 8)} ` +
      `${p(f1(r.tpsWorst), 10)} ${p(f1(r.skew), 6)}`
  );
}
console.log();
console.log(`  ${rows.length} run(s) from ${files.length} file(s) in ${DIR}`);
console.log("  TTFT/ITL in ms (lower better) · TPS in tok/s/user (higher better)");
console.log("  skew = mean TTFT / p50 TTFT. Above ~1.2 means the mean is hiding a tail.\n");
