// Offline tests for agents/ask — no GPU, no tunnel, no internet.
//
//   node --test agents/ask.test.mjs
//
// A fake "vLLM" server plays the model with a fixed script, and a fake web
// page stands in for the internet. We then run the real `ask` script against
// them and check that the loop does the right thing.

import { test } from "node:test";
import assert from "node:assert/strict";
import { createServer } from "node:http";
import { execFile } from "node:child_process";
import { fileURLToPath } from "node:url";

const ASK = fileURLToPath(new URL("./ask", import.meta.url));

// Start an HTTP server on a random free port; resolve to its base URL.
function serve(handler) {
  return new Promise((resolve) => {
    const srv = createServer(handler).listen(0, "127.0.0.1", () =>
      resolve({ srv, url: `http://127.0.0.1:${srv.address().port}` }));
  });
}

const readJson = (req) => new Promise((resolve) => {
  let s = ""; req.on("data", (c) => (s += c)); req.on("end", () => resolve(JSON.parse(s)));
});

function runAsk(args, env) {
  return new Promise((resolve) => {
    execFile("node", [ASK, ...args], { env: { ...process.env, ...env, TAVILY_API_KEY: "", BRAVE_API_KEY: "" } },
      (err, stdout, stderr) => resolve({ code: err?.code ?? 0, stdout, stderr }));
  });
}

// Fake model. `script(request, round)` returns the assistant message for that round.
async function fakeModel(script) {
  const requests = [];
  const { srv, url } = await serve(async (req, res) => {
    const body = await readJson(req);
    requests.push(body);
    const message = script(body, requests.length);
    res.setHeader("Content-Type", "application/json");
    res.end(JSON.stringify({
      choices: [{ message, finish_reason: message.tool_calls ? "tool_calls" : "stop" }],
      usage: { prompt_tokens: 100 * requests.length, completion_tokens: 10 },
    }));
  });
  return { srv, url: url + "/v1", requests };
}

const toolCall = (name, args) => ({
  role: "assistant", content: "",
  tool_calls: [{ id: "call_1", type: "function", function: { name, arguments: JSON.stringify(args) } }],
});

test("no tool call → prints the answer after one round", async () => {
  const m = await fakeModel(() => ({ role: "assistant", content: "Hello!" }));
  const r = await runAsk(["--no-tools", "hi"], { ASK_URL: m.url });
  m.srv.close();

  assert.equal(r.stdout.trim(), "Hello!");
  assert.equal(m.requests.length, 1);
  assert.equal(m.requests[0].tools, undefined, "--no-tools must not send tool schemas");
});

test("tool call → script fetches the page and sends it back, model then answers", async () => {
  const page = await serve((req, res) => {
    res.setHeader("Content-Type", "text/html");
    res.end("<html><script>junk()</script><h1>Secret</h1><p>The answer is 42.</p></html>");
  });

  const m = await fakeModel((body, round) => {
    if (round === 1) return toolCall("fetch_url", { url: page.url });
    // Round 2: the model "reads" the tool result we were sent.
    const tool = body.messages.find((x) => x.role === "tool");
    return { role: "assistant", content: tool.content.includes("42") ? "It's 42." : "no idea" };
  });

  const r = await runAsk(["what is the answer?"], { ASK_URL: m.url });
  m.srv.close(); page.srv.close();

  assert.equal(r.stdout.trim(), "It's 42.");
  assert.equal(m.requests.length, 2, "one round to call the tool, one to answer");

  // Only fetch_url is offered when there's no search key.
  assert.deepEqual(m.requests[0].tools.map((t) => t.function.name), ["fetch_url"]);

  // Round 2 must carry the whole conversation: system, user, assistant call, tool result.
  const roles = m.requests[1].messages.map((x) => x.role);
  assert.deepEqual(roles, ["system", "user", "assistant", "tool"]);

  // HTML was turned into text: script stripped, tags gone.
  const toolMsg = m.requests[1].messages[3];
  assert.equal(toolMsg.tool_call_id, "call_1");
  assert.match(toolMsg.content, /Secret/);
  assert.doesNotMatch(toolMsg.content, /junk|<p>/);
});

test("a broken tool becomes an error message for the model, not a crash", async () => {
  const m = await fakeModel((body, round) => {
    if (round === 1) return toolCall("fetch_url", { url: "http://127.0.0.1:1/nothing-here" });
    const tool = body.messages.find((x) => x.role === "tool");
    return { role: "assistant", content: `saw: ${tool.content.slice(0, 11)}` };
  });
  const r = await runAsk(["fetch it"], { ASK_URL: m.url });
  m.srv.close();

  assert.equal(r.code, 0);
  assert.equal(r.stdout.trim(), "saw: Tool error:");
});

test("a model that never stops calling tools is cut off after 8 rounds", async () => {
  const m = await fakeModel(() => toolCall("unknown_tool", {}));
  const r = await runAsk(["loop forever"], { ASK_URL: m.url });
  m.srv.close();

  assert.equal(r.code, 2);
  assert.equal(m.requests.length, 8);
  assert.match(r.stderr, /Stopped after 8 tool rounds/);
});

test("tunnel down → clear error instead of a hang", async () => {
  const r = await runAsk(["hi"], { ASK_URL: "http://127.0.0.1:1/v1" });
  assert.equal(r.code, 1);
  assert.match(r.stderr, /is the SSH tunnel up/);
});
