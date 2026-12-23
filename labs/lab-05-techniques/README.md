# Lab 05 — the technique A/B

**Chapter:** 5 · **GPU required: YES** · **Cost: ~$7–11** (1.5–2.5 GPU-hours) · **One session**

Lab 04 cost $13.80 and you skipped a second session to save money. So this lab is **one script you
launch and walk away from.** Your thinking time is the most expensive thing on the clock.

It also clears the Chapter 4 debts — prefix caching, the KV wall, `vllm bench serve` — because
they're the same GPU-hour.

---

## What gets tested, and what deliberately doesn't

| Technique | Runnable on 1× H100? | |
|---|---|---|
| FP8 quantization (5.1) | **yes** | the only lossy one |
| Prefix caching (5.3.1) | **yes** | the Ch 4 debt |
| N-gram speculation (5.2.4) | **yes** | no draft model needed |
| Chunked prefill (5.3.4) | **yes** | |
| KV wall (5.3.2) | **yes** | the other Ch 4 debt |
| Tensor Parallelism (5.4.1) | no — needs 2+ GPUs | read it |
| Expert Parallelism (5.4.2) | no — needs an MoE and 8 GPUs | read it |
| Disaggregation (5.5) | no — needs separate engines | read it |

**Not running the last three is the correct call, not a shortfall.** Chapter 5's own rule: the more
traffic you have, the more optimizations you can afford. At 10M tokens/day on an 8B model,
disaggregation would be money set on fire — the book's threshold is 100M–1B tokens/day on a ≥100B
model. Knowing *why you don't need it* is the senior answer in an interview.

---

## Before you launch — $0, 20 minutes

**1. Dry-run the flags.** Flag names drift between vLLM versions and a failed launch still bills you.
On any machine with vLLM installed, or on the pod in its first minute:

```bash
vllm serve --help | grep -E 'speculative|prefix-caching|chunked-prefill|quantization'
```

Fix anything in `run-ab.sh`'s `CONFIGS` block that doesn't match your version. **Especially
`--speculative-config`** — its schema has changed more than once.

**2. Predict.** Fill in [`prediction.md`](prediction.md) in this folder and commit it. The book's numbers to bet against:

| | Prediction to beat |
|---|---|
| FP8 | **30–50%**, not 2× (5.1) |
| Prefix caching | large TTFT win, **zero** ITL change |
| N-gram on code | ITL win, **zero** TTFT change |
| N-gram on prose | ≈ nothing — and that contrast is the finding |

**3. Re-check the price.** Lab 04 taught you this the hard way: you predicted $0.174/M and measured
$0.323/M, and **60% of that miss was stale pricing** ($2.90 listed vs $4.40 paid), not performance.
Put today's real rate in `prices.json` before you predict anything.

---

## The session

Gotchas from Lab 04, already solved — follow them:

```bash
# RunPod: PyTorch template (NOT "vLLM Latest" — it runs the server as PID 1 on a
# moving :latest tag). Container disk 100 GB. SSH key added in Settings BEFORE deploy.
nvidia-smi                      # confirm SXM: HBM3, 700 W cap

pip install uv
uv venv /root/venv --python 3.12
source /root/venv/bin/activate
uv pip install vllm             # bare pip fails on apt-installed PyJWT

apt install -y nodejs           # v18.19 on Ubuntu 24.04, which is enough
tmux new -s lab05               # everything inside tmux
```

Then, from `labs/lab-05-techniques/`:

```bash
RATE_USD_HR=4.40 ./run-ab.sh
```

That's it. It launches vLLM per config, waits for `/health`, runs 400 requests at concurrency 32
(128 for `kv_wall`) with Qwen3's thinking turned off, records the server's peaks with
`watch-metrics.mjs` while the load runs, tears down, and moves on. **~8–12 minutes per config**,
nine configs, then it prints the comparison table.

Each technique is compared against a control that sends the **same prompt**, or the delta measures
the prompt instead of the technique: `ngram_code` against `code_baseline`, `chunked_prefill`
against `long_baseline`, the rest against `baseline`. `kv_wall` has no delta; read its peaks in
`logs/kv_wall.watch.txt`.

Watch the first config come up, confirm it works, then leave it.

### Partial runs

```bash
./run-ab.sh baseline fp8                  # just these two
N=200 CONC=64 ./run-ab.sh prefix_cache    # override the load
node compare.mjs lab05- --base baseline   # re-tabulate any time, $0
```

Everything raw (server logs, metrics dumps, watcher samples, the run transcript, quality outputs)
lands in `logs/`, which is gitignored. Results that get committed are the JSONs in `benchmarks/`.
`compare.mjs` reads `logs/<config>.metrics.txt` when it's there, to correct token counts from the
server's own counter.

---

## The quality check — mandatory, and it's the point

FP8 is the only lossy technique in the chapter. **A speed number without a quality number is not a
result.** Two runs, two files, one `diff`:

```bash
# with the bf16 server up. --max-tokens 2000: Qwen3 thinks first, and at 200 every answer is cut off
mkdir -p logs/quality
node quality-check.mjs --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3-8B --max-tokens 2000 --out logs/quality/quality-bf16.txt
# restart with --quantization fp8, then
node quality-check.mjs --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3-8B --max-tokens 2000 --out logs/quality/quality-fp8.txt

diff logs/quality/quality-bf16.txt logs/quality/quality-fp8.txt && echo "IDENTICAL"
```

Eight prompts at temperature 0, chosen to hit the failure modes quantization is known for:
arithmetic (precision compounds), long-range reference (attention), exact recall (dynamic range on
outliers), code structure, and a false-premise question (calibration).

**Identical output is strong evidence.** Divergence is **not** proof of damage — greedy sampling is
only deterministic in theory and kernel non-determinism is real. It's a signal to go run perplexity
or a real eval, which is what 5.1.3 actually asks for. Either way, record what you saw.

---

## The two Chapter 4 debts

**Prefix caching, finally.** You logged 0.0% hit rate for a whole session while sending the same
prompt every request. Rule it out in this order, one `curl` each:

```bash
curl -s 127.0.0.1:8000/metrics | grep prefix      # 1. metric names (you fixed _total)
grep -i 'prefix\|cache' logs/prefix_cache.log     # 2. is it actually enabled?
```

Third possibility: the prompt is shorter than one cache block. **This was the answer.** vLLM 0.35
on this H100 caches in **64-token blocks** (397,312 tokens ÷ 6,208 blocks in the startup log), and
the default prompt is 36 tokens, so there is never a full block to reuse: 0 hits in Lab 05 as in
Lab 04. To measure caching, give requests a shared prefix well over 64 tokens.

**The KV wall.** Lab 04 read peak KV at **4.1%** because paged KV allocates only the tokens actually
used, and your requests were ~250 tokens. The `kv_wall` config raises `--max-num-seqs` to 256 and uses
the long prompt (`prompts/long.txt`) with up to 600 output tokens, at **128 users**, recording
`watch-metrics.mjs` alongside. Look for **`waiting` climbing while `running` plateaus**, and for
`vllm:num_preemptions_total` above 0.

**Lab 05 did not hit the wall.** The prompt is **2,410 tokens** with the chat template (from
`vllm:prompt_tokens_total`), and with thinking off the answers stopped at ~172 tokens, not 600. At
~2,580 tokens per sequence, 392,192 ÷ 2,580 ≈ 152 fit, so all 128 ran: KV peaked at 83.6% with 0
preemptions. To really hit it: more users (`-c 192`) or answers that don't stop early.

## Also owed, and nearly free

```bash
# reconcile against the standard tool (4.5.1)
vllm bench serve --model Qwen/Qwen3-8B --host 127.0.0.1 --port 8000 \
  --num-prompts 200 --request-rate 8
```

It won't match your harness. **Explaining each discrepancy is the exercise** — different TTFT
definition? token counting? `--request-rate` (open loop) versus your fixed concurrency (closed loop)?
That last one is a real and commonly-missed distinction.

**The network tax:** run the harness once from the pod and once from your laptop in Lagos. The
difference is pure transatlantic round trip, and it's Chapter 1.4.2's inference-vs-end-to-end
distinction with a number on it. Costs one extra bench run.

---

## Tear down

```bash
# FIRST, from your laptop, in the repo root
scp 'vllm_v1:/root/rim/benchmarks/lab01-lab05-*' benchmarks/
scp -r vllm_v1:/root/rim/labs/lab-05-techniques/logs labs/lab-05-techniques/
```

Then **terminate** the pod, not stop. Log the hours in `benchmarks/spend.csv` with a note on what
you actually got for the money.

## Write it up

Published: [I tested 5 inference techniques on one H100. My own benchmark got the best one backwards.](https://dev.to/kingkonsole/i-tested-5-inference-techniques-on-one-h100-my-own-benchmark-got-the-best-one-backwards-3o2m)


**"Every vLLM optimization, measured on one GPU."** This is the most portfolio-valuable artifact in
the whole plan: real deltas with a quality check, on hardware you paid for, against predictions you
committed first. Most posts on this topic reproduce vendor claims.

Lead with the table. Include the technique that **didn't** help — n-gram on prose — because that's
the row that proves you measured rather than copied.
