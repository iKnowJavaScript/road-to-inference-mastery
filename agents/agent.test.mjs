// Offline tests for agents/agent — no GPU, no tunnel, no internet.
//
//   node --test agents/agent.test.mjs
//
// Same idea as ask.test.mjs: a fake "vLLM" plays the model with a scripted
// policy, and a fake web page stands in for the internet. We then run the real
// `agent` script against them and check that the orchestrator → subagent →
// handover → finish machinery behaves.
//
// The fake model classifies each request by the tools it carries:
//   • no tools                 → the PLAN call      → returns a plan
//   • tools incl spawn_subagent → the ORCHESTRATOR  → delegate, then finish
//   • tools incl fetch_url      → a SUBAGENT        → fetch, then finish
// and by whether a tool result is already present, which tells it the round.

import { test } from "node:test";
import assert from "node:assert/strict";
import { createServer } from "node:http";
import { execFile } from "node:child_process";
import { fileURLToPath } from "node:url";

const AGENT = fileURLToPath(new URL("./agent", import.meta.url));

function serve(handler) {
  return new Promise((resolve) => {
    const srv = createServer(handler).listen(0, "127.0.0.1", () =>
      resolve({ srv, url: `http://127.0.0.1:${srv.address().port}` }));
  });
}
const readJson = (req) => new Promise((resolve) => {
  let s = ""; req.on("data", (c) => (s += c)); req.on("end", () => resolve(JSON.parse(s)));
});
function runAgent(args, env) {
  return new Promise((resolve) => {
    execFile("node", [AGENT, ...args],
      { env: { ...process.env, TAVILY_API_KEY: "", ...env } },
      (err, stdout, stderr) => resolve({ code: err?.code ?? 0, stdout, stderr }));
  });
}
const toolCall = (name, args) => ({
  role: "assistant", content: "",
  tool_calls: [{ id: `call_${name}`, type: "function",
    function: { name, arguments: JSON.stringify(args) } }],
});

// A fake model whose behaviour is `policy({ kind, hasResult, body })`.
async function fakeModel(policy) {
  const requests = [];
  const { srv, url } = await serve(async (req, res) => {
    const body = await readJson(req);
    requests.push(body);
    const names = (body.tools ?? []).map((t) => t.function.name);
    const kind = names.length === 0 ? "plan"
      : names.includes("spawn_subagent") ? "orch" : "sub";
    const hasResult = body.messages.some((m) => m.role === "tool");
    const message = policy({ kind, hasResult, names, body });
    res.setHeader("Content-Type", "application/json");
    res.end(JSON.stringify({
      choices: [{ message, finish_reason: message.tool_calls ? "tool_calls" : "stop" }],
      usage: { prompt_tokens: 100, completion_tokens: 10 },
    }));
  });
  return { srv, url: url + "/v1", requests };
}

test("full task: plan → delegate → subagent fetches → handover → finish", async () => {
  const page = await serve((req, res) => {
    res.setHeader("Content-Type", "text/html");
    // A deliberately big page; the handover must shrink it.
    res.end("<html><script>junk()</script><h1>Docs</h1><p>" +
      "BIGPAGE ".repeat(400) + "the secret is 42.</p></html>");
  });

  const m = await fakeModel(({ kind, hasResult }) => {
    if (kind === "plan") return { role: "assistant", content: "1. research it\n2. answer" };
    if (kind === "orch")
      return hasResult
        ? toolCall("finish", { result: "DONE: the secret is 42." })
        : toolCall("spawn_subagent", { task: "find the secret in the docs" });
    // subagent
    return hasResult
      ? toolCall("finish", { result: "SUMMARY: the page says the secret is 42." })
      : toolCall("fetch_url", { url: page.url });
  });

  const r = await runAgent(["do the task"], { ASK_URL: m.url });
  m.srv.close(); page.srv.close();

  // The RESULT (stdout) is the orchestrator's finish() argument.
  assert.equal(r.stdout.trim(), "DONE: the secret is 42.");
  // The plan was printed.
  assert.match(r.stderr, /PLAN/);
  assert.match(r.stderr, /research it/);

  const byKind = (k) => m.requests.filter((b) => {
    const names = (b.tools ?? []).map((t) => t.function.name);
    return k === "plan" ? names.length === 0
      : k === "orch" ? names.includes("spawn_subagent") : names.includes("fetch_url");
  });

  // Exactly one plan call, and it carried no tools.
  assert.equal(byKind("plan").length, 1);

  // A subagent ran and was given ONLY leaf tools — never spawn_subagent.
  const sub = byKind("sub");
  assert.ok(sub.length >= 1);
  for (const b of sub) {
    const names = b.tools.map((t) => t.function.name);
    assert.ok(names.includes("fetch_url"));
    assert.ok(!names.includes("spawn_subagent"), "subagents must not be able to nest");
  }

  // ISOLATION: the big page lived only in the subagent's context…
  const subSawPage = sub.some((b) => JSON.stringify(b.messages).includes("BIGPAGE"));
  assert.ok(subSawPage, "subagent should have fetched the page into its own context");

  // …and never leaked into the orchestrator's context.
  const orch = byKind("orch");
  const orchSawPage = orch.some((b) => JSON.stringify(b.messages).includes("BIGPAGE"));
  assert.ok(!orchSawPage, "the raw page must not leak into the orchestrator (that's the point of a subagent)");

  // HANDOVER: the orchestrator received only the short summary.
  const orchSawSummary = orch.some((b) => JSON.stringify(b.messages).includes("SUMMARY: the page says"));
  assert.ok(orchSawSummary, "the subagent's summary should reach the orchestrator");
});

test("orchestrator that never finishes is stopped at its round budget", async () => {
  // Orchestrator keeps delegating; each subagent finishes immediately.
  const m = await fakeModel(({ kind, hasResult }) => {
    if (kind === "plan") return { role: "assistant", content: "plan" };
    if (kind === "orch") return toolCall("spawn_subagent", { task: "again" });
    return hasResult ? toolCall("finish", { result: "ok" }) : toolCall("finish", { result: "ok" });
  });

  const r = await runAgent(["loop"], { ASK_URL: m.url });
  m.srv.close();

  assert.match(r.stdout, /budget/i);
  // 6 orchestrator rounds (ORCH_STEPS) each spawned one subagent.
  const orchRounds = m.requests.filter((b) =>
    (b.tools ?? []).some((t) => t.function.name === "spawn_subagent")).length;
  assert.equal(orchRounds, 6);
});

test("tunnel down → clear error, not a hang", async () => {
  const r = await runAgent(["hi"], { ASK_URL: "http://127.0.0.1:1/v1" });
  assert.equal(r.code, 1);
  assert.match(r.stderr, /is the SSH tunnel up/);
});
