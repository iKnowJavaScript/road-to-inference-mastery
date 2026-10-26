#!/usr/bin/env node
/**
 * Lab 03 — Tokens per dollar.
 *
 * Chapter 3 is a spec sheet. This turns the spec sheet into the only number
 * that matters when you're choosing hardware: cost per million tokens.
 *
 *   node tco.mjs --model Qwen/Qwen3-8B --bits 8 --batch 32
 *   node tco.mjs --model Qwen/Qwen3-8B --bits 8 --sweep-batch 1,8,32,128,296
 *   node tco.mjs --model deepseek-ai/DeepSeek-V3 --bits 8 --batch 64
 *
 * Reads gpus.json (specs) and prices.json (what you'd actually pay), and the
 * model's config.json from Hugging Face. Zero dependencies, Node 18+.
 */

import { readFileSync } from "node:fs";

const SPECS = JSON.parse(readFileSync(new URL("./gpus.json", import.meta.url))).gpus;
const PRICES = JSON.parse(readFileSync(new URL("./prices.json", import.meta.url)));

const args = {};
for (let i = 2; i < process.argv.length; i += 2)
  args[process.argv[i].replace(/^--/, "")] = process.argv[i + 1];

if (!args.model) {
  console.error("usage: node tco.mjs --model <hf/model-id> [--bits 16|8|4] [--batch 32] [--sweep-batch 1,8,32]");
  process.exit(1);
}

const BITS = Number(args.bits ?? 16);
const BYTES = BITS / 8;
const PRECISION = BITS === 4 ? "fp4" : BITS === 8 ? "fp8" : "bf16";
const SEQ = Number(args.seq ?? 4096);
const HEADROOM = 1.5;   // Ch 3.1.2: weights + at least 50% for KV cache

// ---------------------------------------------------------------------------

async function analyze(modelId) {
  const url = `https://huggingface.co/${modelId}/raw/main/config.json`;
  const r = await fetch(url);
  if (!r.ok) throw new Error(`could not fetch ${url} (HTTP ${r.status}) — private or gated?`);
  const c = await r.json();

  const h = c.hidden_size ?? c.n_embd;
  const L = c.num_hidden_layers ?? c.n_layer;
  const nh = c.num_attention_heads ?? c.n_head;
  const nkv = c.num_key_value_heads ?? nh;
  const d = c.head_dim ?? Math.floor(h / nh);
  const V = c.vocab_size;
  const inter = c.intermediate_size ?? 4 * h;

  const nExp = c.num_experts ?? c.num_local_experts ?? c.n_routed_experts ?? 0;
  const kExp = c.num_experts_per_tok ?? c.moe_topk ?? 0;
  const moeInter = c.moe_intermediate_size ?? inter;
  const isMoE = nExp > 0;

  const attn = h * (nh * d) + 2 * h * (nkv * d) + (nh * d) * h;
  const embed = V * h + (c.tie_word_embeddings ? 0 : V * h);
  const total = embed + L * (attn + (isMoE ? nExp * 3 * h * moeInter : 3 * h * inter));
  const active = embed + L * (attn + (isMoE ? kExp * 3 * h * moeInter : 3 * h * inter));

  return { L, d, nkv, isMoE, total, active, kvPerToken: 2 * L * nkv * d * 2 };
}

/**
 * Decode throughput for one GPU type at a given batch size.
 *
 * Per decode step the GPU must read all the weights once (regardless of batch)
 * and do 2 ops per parameter per sequence in the batch. Whichever of those two
 * takes longer is the step time — that IS the roofline, applied.
 */
function model_on(gpuKey, m, batch) {
  const g = SPECS[gpuKey];
  const flops = g.tflops[PRECISION];
  if (!flops) return { skip: `no ${PRECISION} Tensor Cores` };

  const price = PRICES.prices_usd_per_gpu_hour[gpuKey]?.price;
  if (!price) return { skip: "no price on file" };

  // How many GPUs to hold weights plus KV headroom?
  // (MoE must hold ALL experts in VRAM even though only some are read per token.)
  const residentBytes = m.total * BYTES;
  const kvBytes = m.kvPerToken * SEQ * batch;
  const needBytes = residentBytes * HEADROOM + kvBytes;
  const n = Math.max(1, Math.ceil(needBytes / (g.vram_gb * 1e9)));

  // Scaling across GPUs is optimistic-linear here. Real tensor parallelism
  // loses to interconnect, and a GPU with no NVLink loses a lot more.
  const BW = g.bandwidth_tbs * 1e12 * n;
  const FLOPS = flops * 1e12 * n;

  const memTime = (m.active * BYTES) / BW;        // read the weights once
  const computeTime = (batch * 2 * m.active) / FLOPS;
  const stepTime = Math.max(memTime, computeTime);

  const tps = batch / stepTime;
  const costPerHour = price * n;
  const perMillion = (costPerHour / 3600) / tps * 1e6;
  const opsByte = flops * 1e12 / (g.bandwidth_tbs * 1e12);

  return {
    gpu: g, n, price: costPerHour, tps, perMillion, opsByte,
    bound: computeTime > memTime ? "compute" : "memory",
    saturateBatch: Math.ceil(opsByte * BYTES / 2),
    noNvlink: n > 1 && g.nvlink_gbs === 0,
  };
}

// ---------------------------------------------------------------------------

const pad = (s, w) => String(s).padEnd(w);
const rpad = (s, w) => String(s).padStart(w);

function table(m, batch) {
  const rows = Object.keys(SPECS)
    .map((k) => ({ k, ...model_on(k, m, batch) }))
    .filter((r) => !r.skip)
    .sort((a, b) => a.perMillion - b.perMillion);

  console.log(`\n  BATCH ${batch} · ${PRECISION} · ${SEQ}-token sequences`);
  console.log("  " + "─".repeat(96));
  console.log("  " + pad("GPU", 20) + rpad("GPUs", 5) + rpad("$/hr", 9) +
              rpad("tok/s", 10) + rpad("$/M tok", 10) + rpad("bound", 9) +
              rpad("sat.batch", 11) + "  flag");
  console.log("  " + "─".repeat(96));

  const best = rows[0]?.perMillion;
  for (const r of rows) {
    const flag = [
      r.noNvlink ? "NO NVLINK — multi-GPU will underperform badly" : "",
      r.perMillion === best ? "← cheapest" : "",
    ].filter(Boolean).join(" ");
    console.log("  " + pad(r.gpu.name, 20) + rpad(r.n, 5) +
      rpad("$" + r.price.toFixed(2), 9) + rpad(r.tps.toFixed(0), 10) +
      rpad("$" + r.perMillion.toFixed(3), 10) + rpad(r.bound, 9) +
      rpad(r.saturateBatch, 11) + "  " + flag);
  }

  const skipped = Object.keys(SPECS).map((k) => ({ k, ...model_on(k, m, batch) })).filter((r) => r.skip);
  if (skipped.length)
    console.log("\n  excluded: " + skipped.map((r) => `${SPECS[r.k].name} (${r.skip})`).join(", "));
  return rows;
}

(async () => {
  const m = await analyze(args.model);

  console.log("\n" + "═".repeat(98));
  console.log(`  ${args.model}`);
  console.log("═".repeat(98));
  console.log(`  ${(m.total / 1e9).toFixed(1)}B params` +
    (m.isMoE ? ` (${(m.active / 1e9).toFixed(1)}B active per token — but ALL of them must fit in VRAM)` : " (dense)"));
  console.log(`  ${(m.total * BYTES / 1e9).toFixed(1)} GB of weights at ${BITS}-bit` +
    ` · KV cache ${(m.kvPerToken / 1024).toFixed(1)} KB/token`);
  console.log(`  prices as of ${PRICES.as_of} — RE-CHECK BEFORE SPENDING (${PRICES.source})`);

  const batches = args["sweep-batch"]
    ? args["sweep-batch"].split(",").map(Number)
    : [Number(args.batch ?? 32)];

  for (const b of batches) table(m, b);

  console.log(`
  How to read this
  ────────────────
  $/M tok is the only column that decides a purchase. tok/s alone will mislead you:
  the fastest GPU is rarely the cheapest per token.

  'bound' is Chapter 2's roofline applied to this exact configuration. 'sat.batch'
  is the batch size where that GPU stops being memory bound — below it you are
  paying for compute you cannot use.

  Caveats: multi-GPU scaling here is optimistic-linear. Real tensor parallelism
  loses to the interconnect, and on a GPU with no NVLink it loses badly (Ch 3.2.2).
  This is a ceiling, not a benchmark. Week 3 is where you find out how far off it is.
`);
})().catch((e) => { console.error(`\n  ${e.message}\n`); process.exit(1); });
