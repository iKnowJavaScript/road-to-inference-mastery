#!/usr/bin/env node
/**
 * Lab 05 — the cheapest possible quality check (Ch 5.1.3).
 *
 * Quantization is the one lossy technique in Chapter 5. The production standard
 * is "zero perceptible quality loss", and you cannot claim that without a
 * before-and-after. This is the floor: fixed prompts, temperature 0, dump the
 * output, diff the files.
 *
 *   # against bf16
 *   node quality-check.mjs --base-url http://127.0.0.1:8000/v1 \
 *        --model Qwen/Qwen3-8B --out quality-bf16.txt
 *   # restart vLLM with --quantization fp8, then
 *   node quality-check.mjs --base-url http://127.0.0.1:8000/v1 \
 *        --model Qwen/Qwen3-8B --out quality-fp8.txt
 *
 *   diff quality-bf16.txt quality-fp8.txt && echo "IDENTICAL"
 *
 * Identical output at temperature 0 is strong evidence nothing broke. Divergence
 * is NOT proof of damage — sampling is only deterministic in theory, and kernel
 * non-determinism is real. It is a signal to go and run perplexity or a real
 * eval, which is what 5.1.3 actually asks for.
 */

import { writeFileSync } from "node:fs";

const args = {};
for (let i = 2; i < process.argv.length; i += 2)
  args[process.argv[i].replace(/^--/, "")] = process.argv[i + 1];

if (!args["base-url"] || !args.model) {
  console.error("usage: node quality-check.mjs --base-url <url/v1> --model <name> [--out file.txt] [--max-tokens 200]");
  process.exit(1);
}

const MAXTOK = Number(args["max-tokens"] ?? 200);

// Deliberately spread across the failure modes quantization is known to hit:
// arithmetic (precision errors compound), long-range reference (attention),
// exact recall (dynamic range on outliers), code (structure), and refusal of a
// false premise (calibration).
const PROMPTS = [
  "Compute 847 * 263 step by step, then state the final answer.",
  "List the first 12 prime numbers, separated by commas, and nothing else.",
  "In one sentence: why is LLM decode bound by memory bandwidth rather than compute?",
  "Write a Python function that returns the nth Fibonacci number iteratively. Code only.",
  "A farmer has 17 sheep and all but 9 run away. How many are left? Answer with a number and one sentence of reasoning.",
  "Translate to French, nothing else: 'The cache is full and the queue is growing.'",
  "What is the capital of Burkina Faso? Answer with just the city name.",
  "Continue this JSON exactly and close it: {\"model\": \"qwen\", \"layers\": 36, ",
];

const url = args["base-url"].replace(/\/+$/, "") + "/chat/completions";
const headers = { "Content-Type": "application/json" };
if (args["api-key"] ?? process.env.OPENAI_API_KEY)
  headers.Authorization = `Bearer ${args["api-key"] ?? process.env.OPENAI_API_KEY}`;

const out = [];
for (const [i, prompt] of PROMPTS.entries()) {
  const body = {
    model: args.model,
    messages: [{ role: "user", content: prompt }],
    max_tokens: MAXTOK,
    temperature: 0,            // greedy: always take the top logit
    top_p: 1,
    seed: 1234,                // honoured by vLLM; harmless elsewhere
    stream: false,
  };
  const r = await fetch(url, { method: "POST", headers, body: JSON.stringify(body) });
  if (!r.ok) {
    console.error(`prompt ${i + 1}: HTTP ${r.status} ${(await r.text()).slice(0, 200)}`);
    process.exit(1);
  }
  const j = await r.json();
  const text = j.choices?.[0]?.message?.content ?? "<no content>";
  out.push(`### ${i + 1}. ${prompt}\n${text.trim()}\n`);
  process.stderr.write(`  ${i + 1}/${PROMPTS.length}\r`);
}

const body = out.join("\n");
if (args.out) {
  writeFileSync(args.out, body);
  console.error(`\nwrote ${PROMPTS.length} completions → ${args.out}`);
  console.error(`now diff it against the other precision's file.`);
} else {
  console.log(body);
}
