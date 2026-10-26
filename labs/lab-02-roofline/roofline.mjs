#!/usr/bin/env node
/**
 * Lab 02 — Roofline.
 *
 * Chapter 2.4 as a tool. Give it a real model and a real GPU; it tells you
 * which resource is the bottleneck and what your ceiling is.
 *
 *   node roofline.mjs --model Qwen/Qwen3-8B --gpu h100
 *   node roofline.mjs --model meta-llama/Llama-3.1-70B-Instruct --gpu h100 --bits 8
 *   node roofline.mjs --model Qwen/Qwen3-8B --gpu h100 --batch 32 --seq 4096
 *
 * It reads the model's config.json straight from Hugging Face — the same file
 * the book points at in 2.2.1. Zero dependencies, Node 18+.
 */

// ---------------------------------------------------------------------------
// GPU spec sheet.
//
// DENSE numbers (not the "with sparsity" figures vendors like to headline).
// Verify every row against the vendor spec sheet — that IS Lab 03.
// ---------------------------------------------------------------------------
// tflops is PER PRECISION. You must use the tensor cores that match the
// precision you're storing in — FLOPS roughly double each time precision
// halves (Ch 3.1.1), and an A100 has no FP8 cores at all. Using one
// precision's FLOPS with another's byte count is the easiest way to get a
// wrong answer here, and it is exactly the bug this file used to have.
const GPUS = {
  h100:      { name: "H100 SXM5 80GB",  tflops: { bf16:  989, fp8: 1979, fp4: null }, tbs: 3.35, vram: 80  },
  h100_pcie: { name: "H100 PCIe 80GB",  tflops: { bf16:  378, fp8:  756, fp4: null }, tbs: 2.00, vram: 80  },
  h200:      { name: "H200 SXM 141GB",  tflops: { bf16:  989, fp8: 1979, fp4: null }, tbs: 4.80, vram: 141 },
  a100:      { name: "A100 SXM 80GB",   tflops: { bf16:  312, fp8: null, fp4: null }, tbs: 2.04, vram: 80  },
  l40s:      { name: "L40S 48GB",       tflops: { bf16:  181, fp8:  362, fp4: null }, tbs: 0.86, vram: 48  },
  b200:      { name: "B200 192GB",      tflops: { bf16: 2250, fp8: 4500, fp4: 9000 }, tbs: 8.00, vram: 192 },
};

const args = {};
for (let i = 2; i < process.argv.length; i += 2)
  args[process.argv[i].replace(/^--/, "")] = process.argv[i + 1];

const gpuKey = (args.gpu ?? "h100").toLowerCase();
const gpu = GPUS[gpuKey];
if (!gpu) {
  console.error(`unknown --gpu. options: ${Object.keys(GPUS).join(", ")}`);
  process.exit(1);
}
if (!args.model) {
  console.error("usage: node roofline.mjs --model <hf/model-id> [--gpu h100] [--bits 16] [--batch 1] [--seq 4096]");
  process.exit(1);
}

const BITS = Number(args.bits ?? 16);       // weight precision
const BYTES = BITS / 8;
const BATCH = Number(args.batch ?? 1);
const SEQ = Number(args.seq ?? 4096);

// ---------------------------------------------------------------------------

async function loadConfig(modelId) {
  const url = `https://huggingface.co/${modelId}/raw/main/config.json`;
  const r = await fetch(url);
  if (!r.ok) throw new Error(`could not fetch ${url} (HTTP ${r.status}) — private or gated model?`);
  return r.json();
}

/**
 * Estimate parameter count from the config. Assumes a modern decoder-only
 * transformer with a SwiGLU-style MLP (gate + up + down = 3 matrices).
 * Off by a few percent vs. the real checkpoint; fine for a roofline.
 */
function analyzeConfig(c) {
  const h = c.hidden_size ?? c.n_embd;
  const L = c.num_hidden_layers ?? c.n_layer;
  const nh = c.num_attention_heads ?? c.n_head;
  const nkv = c.num_key_value_heads ?? nh;           // GQA: fewer KV heads than Q heads
  const d = c.head_dim ?? Math.floor(h / nh);
  const V = c.vocab_size;
  const inter = c.intermediate_size ?? 4 * h;

  const isMoE = !!(c.num_experts ?? c.num_local_experts ?? c.n_routed_experts);
  const nExperts = c.num_experts ?? c.num_local_experts ?? c.n_routed_experts ?? 0;
  const kExperts = c.num_experts_per_tok ?? c.moe_topk ?? 0;
  const moeInter = c.moe_intermediate_size ?? inter;

  // attention block, per layer
  const attnPerLayer = h * (nh * d) + 2 * h * (nkv * d) + (nh * d) * h;

  // feed-forward block, per layer
  const denseMlp = 3 * h * inter;
  const moeMlpTotal = nExperts * 3 * h * moeInter;
  const moeMlpActive = kExperts * 3 * h * moeInter;

  const embed = V * h;
  const lmHead = c.tie_word_embeddings ? 0 : V * h;

  const totalParams = embed + lmHead + L * (attnPerLayer + (isMoE ? moeMlpTotal : denseMlp));
  const activeParams = embed + lmHead + L * (attnPerLayer + (isMoE ? moeMlpActive : denseMlp));

  return { h, L, nh, nkv, d, V, inter, isMoE, nExperts, kExperts, totalParams, activeParams };
}

// ---------------------------------------------------------------------------
// the roofline itself
// ---------------------------------------------------------------------------

const fmt = (x, dp = 1) =>
  x >= 1e12 ? (x / 1e12).toFixed(dp) + " T" :
  x >= 1e9  ? (x / 1e9).toFixed(dp)  + " G" :
  x >= 1e6  ? (x / 1e6).toFixed(dp)  + " M" :
  x >= 1e3  ? (x / 1e3).toFixed(dp)  + " K" : x.toFixed(dp) + " ";

function verdict(ai, opsByte) {
  return ai > opsByte
    ? `COMPUTE bound  (${(ai / opsByte).toFixed(1)}x above the balance point)`
    : `MEMORY bound   (${(opsByte / ai).toFixed(1)}x below the balance point)`;
}

const line = (s = "") => console.log(s);
const rule = (c = "─") => line("  " + c.repeat(84));

(async () => {
  const cfg = await loadConfig(args.model);
  const m = analyzeConfig(cfg);

  const PRECISION = BITS === 4 ? "fp4" : BITS === 8 ? "fp8" : "bf16";
  const tflops = gpu.tflops[PRECISION];
  if (!tflops) {
    console.error(`\n  ${gpu.name} has no ${PRECISION} Tensor Cores — pick another --gpu or --bits.\n`);
    process.exit(1);
  }
  const FLOPS = tflops * 1e12;
  const BW = gpu.tbs * 1e12;
  const opsByte = FLOPS / BW;

  const weightBytes = m.activeParams * BYTES;
  const weightReadSec = weightBytes / BW;

  // KV cache: K and V, per layer, per KV head, head_dim wide. fp16 by convention.
  const kvPerToken = 2 * m.L * m.nkv * m.d * 2;

  line();
  rule("═");
  line(`  ${args.model}   on   ${gpu.name}`);
  rule("═");

  line("\n  MODEL");
  line(`    layers ${m.L} · hidden ${m.h} · heads ${m.nh} (KV heads ${m.nkv}) · head_dim ${m.d}`);
  line(`    vocab ${m.V.toLocaleString()} · MLP ${m.inter}` +
       (m.isMoE ? ` · MoE: ${m.nExperts} experts, ${m.kExperts} active` : " · dense"));
  line(`    total params   ${fmt(m.totalParams)}`);
  if (m.isMoE) line(`    active params  ${fmt(m.activeParams)}   <- what gets read per token, alone`);
  line(`    weights @ ${BITS}-bit  ${(weightBytes / 1e9).toFixed(1)} GB` +
       `   (fits in ${gpu.vram} GB? ${weightBytes / 1e9 < gpu.vram * 0.9 ? "yes" : "NO — needs >1 GPU"})`);

  line("\n  GPU BALANCE POINT");
  line(`    ${tflops} TFLOPS (${PRECISION}) ÷ ${gpu.tbs} TB/s  =  ops:byte ${opsByte.toFixed(0)}`);
  line(`    -> this GPU needs ${opsByte.toFixed(0)} operations per byte read, or something idles`);

  // ---- decode: the linear layers, which are most of the weights ----
  // per token: 2 ops per parameter. memory: read the weights once, whatever the batch.
  const decodeAI = (2 * BATCH) / BYTES;
  const batchToSaturate = Math.ceil((opsByte * BYTES) / 2);

  line("\n  DECODE  (token generation — the memory-bound phase)");
  line(`    arithmetic intensity at batch ${BATCH}:  ${decodeAI.toFixed(1)}`);
  line(`      ${verdict(decodeAI, opsByte)}`);
  line(`    ceiling, one user: ${(1 / weightReadSec).toFixed(0)} tok/s ` +
       `(${(weightReadSec * 1000).toFixed(2)} ms per weight read)`);
  line(`    ceiling, whole GPU at batch ${BATCH}: ${(BATCH / weightReadSec).toFixed(0)} tok/s`);
  line(`    ** batch size needed to stop being memory bound: ${batchToSaturate} **`);
  if (BYTES < 2)
    line(`       (roughly the same at 16-bit: FLOPS double exactly as bytes halve, so`);
  if (BYTES < 2)
    line(`        quantizing doubles your throughput but does NOT lower this bar)`);

  // ---- prefill ----
  const prefillAI = (2 * SEQ * BATCH) / BYTES;
  const crossover = Math.ceil((opsByte * BYTES) / 2);
  line(`\n  PREFILL  (processing a ${SEQ}-token prompt — the compute-bound phase)`);
  line(`    arithmetic intensity: ${prefillAI.toFixed(0)}`);
  line(`      ${verdict(prefillAI, opsByte)}`);
  line(`    crossover: prompts longer than ~${crossover} tokens are compute bound`);

  // ---- attention kernel, standard vs FlashAttention ----
  // standard: S and P (N x N) are written to HBM and read back
  const N = SEQ, d = m.d;
  const memStd = 2 * (4 * N * d + 4 * N * N);
  const memFlash = 2 * (4 * N * d);
  const attnFlops = 4 * N * N * d + N * N;
  const aiStd = attnFlops / memStd;
  const aiFlash = attnFlops / memFlash;

  line(`\n  ATTENTION KERNEL  (N=${N}, d=${d}, fp16)`);
  line(`    standard        ${(memStd / 1e6).toFixed(1).padStart(7)} MB moved · AI ${aiStd.toFixed(0).padStart(5)}  ${verdict(aiStd, opsByte)}`);
  line(`    FlashAttention  ${(memFlash / 1e6).toFixed(1).padStart(7)} MB moved · AI ${aiFlash.toFixed(0).padStart(5)}  ${verdict(aiFlash, opsByte)}`);
  line(`    -> FlashAttention moves ${(memStd / memFlash).toFixed(0)}x less memory for identical math,`);
  line(`       raising arithmetic intensity ${(aiFlash / aiStd).toFixed(0)}x and flipping the bottleneck.`);
  line(`    note: standard attention AI converges to head_dim/2 = ${((4 * d + 1) / 8).toFixed(0)} as N grows.`);
  line(`          Sequence length cannot fix it. Head dimension sets it.`);

  // ---- KV cache pressure ----
  const kvBytesAtSeq = kvPerToken * SEQ;
  const freeVram = gpu.vram * 1e9 - weightBytes;
  line(`\n  KV CACHE`);
  line(`    ${(kvPerToken / 1024).toFixed(1)} KB per token · ${(kvBytesAtSeq / 1e9).toFixed(2)} GB for a ${SEQ}-token sequence`);
  if (freeVram > 0)
    line(`    ${(freeVram / 1e9).toFixed(1)} GB free after weights -> room for ~${Math.floor(freeVram / kvBytesAtSeq)} concurrent ${SEQ}-token sequences`);
  else
    line(`    weights already exceed VRAM — no room for a cache on one GPU`);

  rule();
  line("  Compare the single-user ceiling above against your best measured Lab 01 TPS.");
  line("  The gap between them is what the rest of the book is for.\n");
})().catch((e) => {
  console.error(`\n  ${e.message}\n`);
  process.exit(1);
});
