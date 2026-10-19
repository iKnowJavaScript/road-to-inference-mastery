# Lab 01 — Latency Truth

**Chapter:** 1.4 (Measuring Latency and Throughput) · **GPU required:** no · **Cost:** $0
**Time:** 60–90 minutes

## Why this lab is first

Chapter 1 tells you that TTFT and TPS are the metrics, that TPS is ambiguous, that the
distribution is right-skewed, and that means lie. You will nod along. That's the problem.

So before we touch a GPU, you build the instrument. Every optimization in weeks 2–5 gets judged
by this harness, so its numbers need to be numbers you trust — which means you need to have
written the code that produces them.

## What's here

**The lab exists in two languages. Use the JavaScript one.** Both produce identical output and
identical JSON, so it makes no difference to your results — but you can *read* the JS one, and
the whole point of Lab 01 is owning the instrument.

| File | What it is |
|---|---|
| **`bench.mjs`** | **The harness (JS).** Fires requests at an endpoint, timestamps every token, reports percentiles. Zero dependencies — Node 18+ only. |
| **`mock-server.mjs`** | **A fake inference endpoint (JS).** Simulates prefill/decode, a slow tail, and contention. No GPU, no API key, no cost. |
| `bench.py` | The same harness in Python. Keep it — it's your Python primer (see below). |
| `mock_server.py` | The same fake endpoint in Python. |
| `requirements.txt` | Only needed for the Python version (`httpx`). |

### Two programs, two roles

Whichever language you use, you're running **two separate things**:

- **The mock server** is a fake OpenAI API listening on port 8129. It has no model. It just sleeps
  for realistic amounts of time and streams back random words — it is *pretending* to be slow in
  the specific ways a real GPU is slow.
- **The harness** is the client. It fires N requests at that server, stopwatches every token as it
  arrives, and prints the percentile table.

So you'll have a fake GPU on your laptop and a stopwatch pointed at it.

## Setup

Nothing to install for the JS version:

```bash
cd labs/lab-01-latency-truth
node --version        # need v18 or newer
```

<details>
<summary>Python version setup (optional)</summary>

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
</details>

## Run it

### 1. The mock — see the skew

```bash
node mock-server.mjs &
node bench.mjs --base-url http://127.0.0.1:8129/v1 --model mock -n 40 -c 4 --max-tokens 60
```

**What each piece of that means:**

| Piece | Meaning |
|---|---|
| `node mock-server.mjs` | Run the fake endpoint |
| `&` | Run it **in the background** so you get your prompt back. Without this it holds the terminal and you can't type the next line. |
| `--base-url` | Where to send requests |
| `-n 40` | 40 requests total |
| `-c 4` | 4 in flight at once |
| `--max-tokens 60` | ask for 60 tokens back per request |

When you're done, stop the background server with `pkill -f mock-server.mjs`.

Look at the `SKEW` line. On my smoke run: **mean TTFT 271ms, P50 110ms, P99 1724ms.** The mean is
2.45x the median and 6x lower than the P99. If you had shipped an SLO written against that mean,
one user in a hundred would be waiting nearly two seconds for the first token and your dashboard
would say everything is fine.

That's Kiely's point in 1.4.1, but now it's your number.

Then re-run with `--tail-rate 0.0` on the mock and watch the mean and P50 converge. The skew isn't
noise — it's a *specific population* of slow requests, and finding out what they have in common
is what performance work actually consists of.

### 2. The sweep — see the trade

```bash
node bench.mjs --base-url http://127.0.0.1:8129/v1 --model mock \
               --sweep 1,2,4,8,16 -n 40 --max-tokens 60
```

My run:

```
 conc |  TTFT p50 | perc TPS p50 |  total TPS
    1 |      94.4 |         86.3 |       67.7
    2 |      99.5 |         76.8 |      117.0
    4 |     111.2 |         59.1 |      175.9
    8 |     132.1 |         41.8 |      255.7
```

Perceived TPS **halves** while total TPS **quadruples**. This is the latency-versus-throughput
trade from 1.2.2, and it is the reason "TPS" as a single word is useless. A vendor quoting
"250 tokens/sec" could mean either column.

### 3. A real endpoint

```bash
export OPENAI_API_KEY=...
node bench.mjs --base-url https://api.openai.com/v1 --model gpt-4o-mini -n 40 -c 4 --label openai
```

Works against anything OpenAI-compatible: OpenAI, Together, Fireworks, Groq, Baseten, OpenRouter,
a local Ollama (`http://localhost:11434/v1`), or your own vLLM server in Week 3.

## The assignment

Do all four. Write the answers into `notes/ch01-prerequisites.md` under "Your measurement".

1. **Profile two shared endpoints** serving a similar-size model — one you'd expect to be fast
   (Groq, Cerebras) and one general-purpose. Same prompt, same max_tokens, same concurrency.
   Which wins on TTFT? Which wins on perceived TPS? Are they the same provider?

2. **Find the skew.** Report mean/P50 and P99/P50 for TTFT on a real endpoint. If a product
   requirement said "first token within 500ms," what percentage of your requests actually met it?
   (Not the average — the percentage.)

3. **Separate inference from end-to-end.** Run the harness from your Mac, then from a cheap VM in
   the provider's own region. The difference is your network tax. Ch 1.4.2's rule:
   *fast inference + slow end-to-end → fix infrastructure, not the model.* Quantify your tax.

4. **Vary prompt length.** Run with a 100-token prompt and a 4000-token prompt, same output length.
   TTFT should scale with input; perceived TPS should barely move. Confirm this — it's your first
   direct observation that **prefill and decode are different machines**, which is the entire
   foundation of Chapter 2 and the reason disaggregation (5.5) exists.

## What to write up

Post title: **"TPS is not one number."** Lead with the sweep table. The argument writes itself:
one number, two meanings, opposite directions. Most people writing about LLM performance online
get this wrong, which makes it a good first post — it's a real correction, made with your own data,
and it's short.

## Where the numbers go

`benchmarks/` — the JSON is written there automatically. Commit it. Six weeks from now the value
of this repo is the measurements, not the code.

## About Python (you will need it, but not yet)

Use the JS version for this lab. But be aware of what's coming: **the entire inference ecosystem
is Python.** vLLM, SGLang, TensorRT-LLM, Hugging Face Transformers, the benchmarking tools — all
of it. From Week 3 onward you'll be reading and running Python whether you like it or not.

The good news is you don't have to *learn* Python as a separate project. You have the same program
written twice, in two languages, doing exactly the same thing. Open `bench.mjs` and `bench.py`
side by side and read them against each other. Reading a program you already understand is the
fastest way into a language.

The handful of translations that cover most of what you'll see:

| JavaScript | Python |
|---|---|
| `const x = 1` | `x = 1` |
| `arr.map(f)` / `arr.filter(f)` | `[f(x) for x in arr]` / `[x for x in arr if f(x)]` |
| `{ a: 1 }` | `{"a": 1}` (a *dict* — same thing) |
| `class X { get y() {...} }` | `class X:` + `@property def y(self)` |
| `async function` / `await` | `async def` / `await` (near-identical) |
| `Promise.all([...])` | `asyncio.gather(...)` |
| `null` / `undefined` | `None` |
| `arr.length` | `len(arr)` |
| `` `${a} and ${b}` `` | `f"{a} and {b}"` |
| `// comment` | `# comment` |
| `{ }` braces for blocks | **indentation** for blocks |

That last row is the only one that trips people up in practice. Python has no braces — the
indentation *is* the syntax.

## Notes on the harness

- **Token counting is by streamed chunk**, not by tokenizer. For most OpenAI-compatible servers one
  chunk is one token, but this is an approximation — verify against `usage` if your provider
  returns it. Chunk-based counting is what you want for ITL anyway, since it measures *arrival*.
- The first request is a throwaway warm-up so TLS/connection setup doesn't pollute request #1.
- Percentiles are nearest-rank, no interpolation. With n=40 your P99 is effectively your max —
  use n≥200 before you take a P99 seriously.
- Failed requests are recorded, not hidden. A timeout is a latency data point.
