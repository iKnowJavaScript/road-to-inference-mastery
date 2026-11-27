# Lab 04 — vLLM in anger

**Chapter:** 4 · **GPU required: YES** · **Cost: ~$6–10** · **Time:** 2–3 hours

The first time you spend money. Also the first time you can see inside the server — which resolves the ambiguity that made your OpenRouter run so confusing.

**The model: `Qwen/Qwen3-8B`.** Deliberately the one you already measured at **21 tok/s** through someone else's API. Now you serve it yourself and find out what it can actually do.

---

## Before you spend a cent

> **Rule: the prediction goes on disk before the instance exists.** A measurement against a written
> prediction is worth several times one taken blind — and if you measure first you will rationalise
> whatever you see.

Fill in `prediction.md`. The commands that give you each number are listed in it. Five minutes.

Then commit it:

```bash
git add labs/lab-04-vllm/prediction.md
git commit -m "lab04: predictions before renting hardware"
```

Now you can't quietly move the goalposts.

---

## 1 · Rent the GPU

One **H100 SXM 80GB**. From `prices.json` that's ~$2.90/hr, so a careful session is $6–10.

```
RunPod → Pods → H100 SXM → template: "RunPod PyTorch 2.x" → 100 GB volume
```

Pick whatever provider you verified in Lab 03. Two things to get right:

- **SXM, not PCIe.** Lab 03's table shows why: PCIe is 2.0 TB/s against SXM's 3.35, and providers
  advertise both as "H100." Your whole prediction is built on 3.35.
- **≥100 GB disk.** Model weights download to disk before loading to VRAM. 16 GB of weights plus a
  pip environment on a 20 GB volume fails halfway through, which costs you GPU-minutes.

**Start a timer the moment it boots.** Write the launch time in `benchmarks/spend.csv` now, not
later.

## 2 · Install and serve

```bash
nvidia-smi                      # confirm you got what you paid for

# install into a venv: a bare `pip install` dies on Ubuntu's apt-installed PyJWT
pip install uv
uv venv /root/venv --python 3.12
source /root/venv/bin/activate  # repeat in every new terminal that runs vllm/python
uv pip install vllm

vllm serve Qwen/Qwen3-8B \
  --max-model-len 4096 \
  --max-num-seqs 64 \
  --gpu-memory-utilization 0.90 \
  --port 8000
```

What each flag is doing, because these four are the lab:

| Flag | Why it's here |
|---|---|
| `--max-model-len 4096` | Context window. **This sets your KV cache size per sequence** — the 0.604 GB figure from Lab 03 assumed exactly this. |
| `--max-num-seqs 64` | The **server-side batch size cap**. This is the "batching" knob — the thing you could never set from the client. |
| `--gpu-memory-utilization 0.90` | How much VRAM vLLM may claim. The 90% in Lab 03's arithmetic. |

First launch downloads ~16 GB and compiles. **Expect 3–8 minutes** — and notice that you are paying
for all of it. That's a cold start, and it's Chapter 7's problem arriving early.

Confirm it's alive:

```bash
curl -s 127.0.0.1:8000/v1/models | head
curl -s 127.0.0.1:8000/metrics | grep -c vllm:     # should be dozens of lines
```

## 3 · Measure both sides at once

Two terminals. This is the part you couldn't do before.

```bash
# terminal 1 — the server's own view
node watch-metrics.mjs --url http://127.0.0.1:8000 --interval 500 --out ../../benchmarks/lab04-server-c32.json

# terminal 2 — your client's view
node ../lab-01-latency-truth/bench.mjs \
  --base-url http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen3-8B \
  -n 400 -c 32 --max-tokens 200 --label lab04-c32
```

Ctrl-C terminal 1 when the harness finishes, and you get the server-side summary.

**Run the harness on the GPU box itself.** Node is already there, or `apt install -y nodejs`. Running
it from your laptop in Lagos adds hundreds of milliseconds of transatlantic round trip to every
TTFT and you'll spend an hour chasing it. (Measuring that gap on purpose is experiment 5.)

**Use `127.0.0.1`, not `localhost`.** Node 18 resolves `localhost` to `::1` first, vLLM listens on
IPv4 only, and every request fails with `fetch failed` while `curl` works fine.

Run all three terminals inside one `tmux` session (`apt install -y tmux && tmux new -s vllm`, new
window with `Ctrl-b c`) so a dropped SSH connection doesn't kill the server mid-run.

---

## The experiments

**1 · Baseline, and the reckoning.** The command above. Then put three numbers side by side:

| | tok/s/user |
|---|---|
| Lab 02 ceiling (bf16, batch 1) | 205 |
| What you predicted | ? |
| What you measured | ? |
| OpenRouter, same model | 21 |

The last row is the point of this lab. You now own the deployment, so every gap between rows 1 and 3
is *yours to explain* rather than someone else's black box.

**2 · The KV cache wall, under test.** Lab 03 predicted a single H100 fits ~105 sequences at 4096
context and needs ~296 to saturate. Sweep it and watch `KV %` in terminal 1:

```bash
node ../lab-01-latency-truth/bench.mjs --base-url http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen3-8B --sweep 1,8,32,64,128 -n 200 --max-tokens 200 --label lab04-sweep
```

> **This sweep alone will not find the wall.** vLLM's KV cache is paged: it allocates for tokens
> actually used, not for `--max-model-len`. A short prompt plus 200 output tokens is ~250 tokens per
> request, so even 128 requests fill ~8% of the cache, and `running` stops at 64 because of
> `--max-num-seqs`, not memory. To test Lab 03's prediction, restart with `--max-num-seqs 256` and
> make each request long: `--max-tokens 3800`, or a ~3,500-token `--prompt-file`. Before you
> measure, read vLLM's own answer from the startup log:
> `grep -E "KV cache size|Maximum concurrency"` on the server output.

Watch for the moment **`waiting` starts climbing while `running` stops climbing.** That is the wall.
Record the `running` value where it plateaus — that's your real achievable batch size, and it's the
number Lab 03 tried to predict. Also try raising `--max-num-seqs` to 256 and see whether `running`
can actually get there, or whether the cache stops it first.

**3 · Queue versus compute — the question you couldn't answer.** From the baseline run, compare:

```
client-side TTFT p50   (bench.mjs)
server-side TTFT p50   (watch-metrics.mjs)
peak requests WAITING  (watch-metrics.mjs)
```

With OpenRouter you measured 19 seconds and had no way to tell computation from queueing. Here you
can. Work out what fraction of your TTFT is queue, and sanity-check it against `waiting`.

**4 · Prefix caching, measured.** Restart with `--enable-prefix-caching` and run the harness with
the same prompt every time (it already does). Watch `prefix cache hit rate` in the summary and
compare TTFT against the baseline. Then run with a long shared document prefix. **This is the
technique you guessed at back in Chapter 0** — now put a number on it.

**5 · The network tax.** Run the harness from the GPU box, then from your laptop, same settings.
The difference is pure network. That's Chapter 1.4.2's inference-vs-end-to-end distinction, measured.

**6 · Reconcile against the standard tool.** vLLM ships its own benchmark:

```bash
vllm bench serve --model Qwen/Qwen3-8B --host 127.0.0.1 --port 8000 \
  --num-prompts 200 --request-rate 8
```

Its numbers will not exactly match yours. **Find out why** — different TTFT definition? different
token counting? request-rate instead of fixed concurrency? Every discrepancy you can explain is a
thing you now understand about benchmarking, and this is why 4.5.2 says change one variable at a time.

---

## 4 · Destroy the instance

```bash
# copy results off the box FIRST
#   scp / rsync ../../benchmarks/lab04-*.json  → your laptop
```

Then **terminate the pod.** Not stop — terminate. A stopped pod on some providers still bills for
storage, and a forgotten H100 is $70 a day.

Log it:

```
date,provider,instance,gpu,hours,rate_usd_hr,total_usd,lab,notes
2026-10-26,RunPod,...,H100 SXM 80GB,2.4,2.90,6.96,lab04,"baseline + sweep + prefix caching"
```

## 5 · Write it up

**"I rented an H100 to find out what a shared API was hiding."** You have the strongest possible
structure: a prediction made in public, a measurement that tests it, and the OpenRouter number as a
foil. Whether your prediction was right matters far less than that you made it first.

---

## Cost discipline

The one habit that keeps this cheap: **the GPU is only for things that need the GPU.** Writing
scripts, reading output, thinking about what to try next — do all of that with the pod terminated.
Rent, run the planned experiments, copy the results off, terminate.

Decide your experiments *before* you launch. An idle H100 costs the same as a busy one.
