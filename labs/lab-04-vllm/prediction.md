# Lab 04 — predictions

**Fill this in and commit it BEFORE renting the GPU.** Everything here comes from Labs 02 and 03,
which cost nothing. Once it's committed you can't move the goalposts.

Date: 27/10/2026 · Model: `Qwen/Qwen3-8B` · GPU: H100 SXM 80GB · precision: bf16 · context: 4096

---

## Where the numbers come from

```bash
# ceilings, arithmetic intensity, KV cache pressure
node ../lab-02-roofline/roofline.mjs --model Qwen/Qwen3-8B --gpu h100 --batch 32 --seq 4096

# cost per million tokens, and the saturation batch
node ../lab-03-spec-sheet/tco.mjs --model Qwen/Qwen3-8B --bits 16 --batch 32
```

---

## 1 · Single-user decode

| | |
|---|---|
| Theoretical ceiling (Lab 02) | 205 tok/s |
| **I predict I will measure** | 205 tok/s |
| My reasoning | Real kernels reach 60–85% of peak bandwidth, plus per-token overhead from sampling and the scheduler. |

*(For reference: 205 tok/s is the bf16 ceiling. You measured 21 tok/s for this model through
OpenRouter. Your own deployment should land between those. Where, and why?)*

## 2 · At batch 32

| | Prediction |
|---|---|
| perceived TPS p50 | 145 tok/s/user |
| total TPS | 4,640 tok/s |
| TTFT p50 | 120 ms |
| Will it be memory bound or compute bound? | compute |

## 3 · The KV cache wall

Lab 03 said: ~105 sequences fit at 4096 context; ~296 needed to saturate.

| | Prediction |
|---|---|
| `running` will plateau at about | 105 requests |
| `waiting` will start climbing at about concurrency | 128 |
| peak KV cache usage will reach | 85 % |
| If I set `--max-num-seqs 256`, `running` will actually reach | 256 |

## 4 · Queue versus compute

| | Prediction |
|---|---|
| At concurrency 32, the share of client TTFT that is queueing | 0 % |
| At concurrency 128, the share that is queueing | 30 % |

## 5 · Prefix caching

Same prompt on every request, so the hit rate should be high.

| | Prediction |
|---|---|
| prefix cache hit rate | 90 % |
| TTFT p50 improvement vs baseline | 20 % |

## 6 · The H200 bet (carried over from Lab 03, assignment 7)

The H200 has identical FLOPS to the H100 — only bandwidth (3.35 → 4.8 TB/s) and capacity
(80 → 141 GB) change.

| | Prediction |
|---|---|
| Effect on TTFT | Long prompts: ~unchanged (prefill is compute bound, same FLOPS). Short prompts like mine: up to ~1.4× faster (memory bound) |
| Effect on tokens/sec | ~1.43× (4.8 ÷ 3.35): single-user ceiling 205 → ~294 tok/s |
| Effect on the batch size needed to saturate | 207 |
| Effect on how many sequences FIT | ~183 at 4096 context ((141 × 0.9 − 16.4) ÷ 0.604 GB), up from 105 |

*(You don't need an H200 to record this. If you ever rent one, this is the bet.)*

## 7 · Cost

| | Prediction |
|---|---|
| $/M tokens at batch 32 (Lab 03 said) | $0.123 |
| **I predict my real deployment achieves** | $0.174 ($2.90/hr ÷ (4,640 tok/s × 3600) × 1M) |
| Why the gap | throughput is below the ceiling. A real session also includes boot time, model download, and idle time that you pay for without generating tokens. |

---

## Afterwards

Come back and fill in what actually happened. **Where you were wrong is the interesting part** —
a prediction that misses by 3× tells you something is missing from your model of the system, and
finding out what is the whole point of the exercise.

| Prediction | Predicted | Measured | Off by | Why |
|---|---|---|---|---|
| single-user tok/s | 205 | 149.3 | −27 % | ITL 6.7 ms vs the 4.9 ms the roofline allows. Real kernels don't sustain 3.35 TB/s, decode also reads KV cache, and every step pays scheduler/sampling/kernel-launch overhead. 73 % of ceiling. |
| perceived TPS @ 32 | 145 | 131.7 | −9 % | Close. Each step now also reads 32 sequences' KV cache, and new requests' prefills interleave with decode steps. |
| total TPS @ 32 | 4,640 | 3,782 | −18 % | Per-user speed was lower, and total TPS also counts each request's TTFT and the gap before a worker sends its next request (3,782 ÷ 32 = 118 < 131.7). |
| batch 32: memory or compute bound? | compute | memory | wrong | `tco.mjs` said memory: saturation is ~296, so batch 32 is far below it. Confirmed by 1 → 64 users giving 40× total throughput for only −18 % per user. |
| sequences that fit at 4096 | 105 | 97 | −8 % | KV per token was exact (144 KiB). Less memory was left after weights, CUDA graphs and activation reserve: 54.6 GiB. |
| `running` plateau | 105 | 64 | n/a | Hit `--max-num-seqs 64` first. The KV wall was never tested. |
| `waiting` climbs at concurrency | 128 | 128 | ✓ | Right answer, wrong reason: the 64 cap, not the KV cache. |
| peak KV % | 85 % | 4.1 % | ~20× | Paged KV cache allocates per token *used*, not per `--max-model-len`. Requests were ~250 tokens, not 4,096. |
| queue share of TTFT @ 128 | 30 % | ~91 % | 3× | 64 running + 64 waiting: TTFT p50 went 144 → 1,651 ms while per-user TPS stayed at 123. Almost all of it was queueing. |
| prefix cache hit rate | 90 % | 0.0 % (not run) | n/a | Experiment 4 not run. Server log shows 0.0 % throughout, so caching was likely off by default. |
| $/M tokens | $0.174 | $0.323 | 1.86× | Price 1.52× ($4.40 RunPod vs $2.90 Ori) ÷ throughput 0.82×. At concurrency 64: $0.207. |
