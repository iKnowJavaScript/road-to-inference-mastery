#!/usr/bin/env node
/**
 * A deliberately imperfect OpenAI-compatible streaming endpoint. (Node version)
 *
 * Purpose: let you develop and understand the harness at zero cost, and — more
 * importantly — let you SEE a right-skewed latency distribution on demand.
 *
 * It fakes the two phases of LLM inference:
 *   prefill -> a TTFT that scales with prompt length, plus a slow tail
 *   decode  -> a steady inter-token latency that DEGRADES as concurrency rises,
 *              which is what real continuous batching actually does to you
 *
 *   node mock-server.mjs --port 8129 --tail-rate 0.08
 *
 * Zero dependencies. This is a teaching prop, not a server.
 *
 * ---------------------------------------------------------------------------
 * THESE SEVEN NUMBERS ARE THE WHOLE MODEL OF INFERENCE. Change them, re-run
 * the harness, and watch which output moves. That is the fastest way to build
 * intuition for what each one does in a real system.
 * ---------------------------------------------------------------------------
 */

import { createServer } from "node:http";

const CFG = {
  baseTtftMs: 90,          // fixed prefill overhead
  ttftPer1kPromptMs: 45,   // prefill scales with prompt length (compute-bound)
  baseItlMs: 11,           // ~90 tok/s/user when idle (memory-bound)
  itlJitterMs: 2.5,
  tailRate: 0.08,          // fraction of requests that hit a slow path
  tailMs: 1400,            // how slow that path is
  contentionItlMs: 1.8,    // added ITL per concurrent in-flight request
};

const WORDS =
  "prefill decode attention kernel batch cache quantize speculate latency throughput bandwidth memory tensor parallel token".split(
    " "
  );

let inflight = 0;

const sleep = (ms) => new Promise((r) => setTimeout(r, Math.max(0, ms)));
const pick = (a) => a[Math.floor(Math.random() * a.length)];

/** Box-Muller — Node has no gaussian built in. */
function gauss(mean, sd) {
  const u = 1 - Math.random();
  const v = Math.random();
  return mean + sd * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function sendChunk(res, model, content, finish = null) {
  const payload = {
    id: "chatcmpl-mock",
    object: "chat.completion.chunk",
    created: Math.floor(Date.now() / 1000),
    model,
    choices: [
      { index: 0, delta: content === null ? {} : { content }, finish_reason: finish },
    ],
  };
  res.write(`data: ${JSON.stringify(payload)}\n\n`);
}

async function stream(res, model, promptTokens, maxTokens, concurrent) {
  res.writeHead(200, {
    "Content-Type": "text/event-stream",
    "Cache-Control": "no-cache",
    Connection: "keep-alive",
  });

  // ---- prefill: compute-bound, scales with prompt length ----
  let ttft =
    CFG.baseTtftMs +
    (CFG.ttftPer1kPromptMs * promptTokens) / 1000 +
    CFG.contentionItlMs * (concurrent - 1) * 3;
  if (Math.random() < CFG.tailRate) {
    ttft += CFG.tailMs * (0.6 + Math.random() * 0.8);
  }
  await sleep(ttft);

  // ---- decode: bandwidth-bound, degraded by batch neighbours ----
  const itlBase = CFG.baseItlMs + CFG.contentionItlMs * (concurrent - 1);
  for (let i = 0; i < maxTokens; i++) {
    if (res.destroyed) return;
    if (i) await sleep(gauss(itlBase, CFG.itlJitterMs));
    sendChunk(res, model, pick(WORDS) + " ");
  }
  sendChunk(res, model, null, "length");
  res.write("data: [DONE]\n\n");
  res.end();
}

function parseFlags(argv) {
  const out = { port: 8129 };
  for (let i = 2; i < argv.length; i += 2) {
    const k = argv[i].replace(/^--/, "");
    const v = Number(argv[i + 1]);
    if (k === "port") out.port = v;
    if (k === "tail-rate") CFG.tailRate = v;
    if (k === "base-itl-ms") CFG.baseItlMs = v;
  }
  return out;
}

const { port } = parseFlags(process.argv);

createServer((req, res) => {
  if (req.method !== "POST" || !req.url.replace(/\/+$/, "").endsWith("/chat/completions")) {
    res.writeHead(404).end();
    return;
  }
  let body = "";
  req.on("data", (c) => (body += c));
  req.on("end", async () => {
    let parsed;
    try {
      parsed = JSON.parse(body || "{}");
    } catch {
      res.writeHead(400).end();
      return;
    }
    const maxTokens = Number(parsed.max_tokens) || 128;
    const model = parsed.model ?? "mock";
    const prompt = (parsed.messages ?? []).map((m) => m.content ?? "").join("");
    const promptTokens = Math.max(1, Math.floor(prompt.length / 4));

    inflight++;
    try {
      await stream(res, model, promptTokens, maxTokens, inflight);
    } finally {
      inflight--;
    }
  });
}).listen(port, "127.0.0.1", () => {
  console.log(
    `mock inference endpoint → http://127.0.0.1:${port}/v1 ` +
      `(tailRate=${CFG.tailRate}, baseItl=${CFG.baseItlMs}ms)`
  );
});
