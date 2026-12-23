# Ch 5 — Techniques

*The chapter you can finally act on, because you now have a server you control. Read the chapter,
then this. Your Lab 04 numbers are the control group for everything here.*

---

## Two principles before the five techniques

Chapter 1 gave you one: **the more constraints you introduce, the better you can perform.**
Chapter 5 adds a second, and it's the one that decides what's worth your time:

> **The more traffic you have, the more optimizations you can afford.**

Higher parallelism, cache-aware routing, dynamic disaggregation — these only pay off with many GPUs
serving one model at real volume. On your single rented H100, half of this chapter is reading, not
running. That's not a gap in your education; it's the correct conclusion from the principle.

And the warning worth taking seriously: **techniques interact, sometimes badly.** Quantizing the KV
cache helps disaggregation. Raising batch size *starves speculation* of the spare compute it needs.
Kiely's anecdote — a Baseten engineer trying **77 configurations** by script before finding the one
that doubled a customer's TPS — is the honest picture of this work. Which is why Lab 05 is a script,
not a sequence of manual experiments.

---

## 5.1 Quantization — the only lossy technique in the chapter

Everything else in Chapter 5 is lossless. Quantization is the one that can make your model dumber,
and the book is blunt about the standard: **zero perceptible quality loss.**

**What it buys you:** halving precision improves *both* phases — prefill gets Tensor Cores with
twice the FLOPS, decode moves half the bytes. But not 2×: real-world gain for one level of precision
is **30–50%**. The overhead of scale factors eats the rest.

> Note how that squares with your Lab 02 finding. The *saturation batch* doesn't move when you
> quantize, because FLOPS double as bytes halve. What moves is throughput at any given batch, and
> the memory you free. 30–50% is the honest number to predict for Lab 05.

**Why precision loss compounds** — the clearest table in the book:

| π at | squared | cubed |
|---|---|---|
| 3.14159 | 9.869588 | 31.006198 |
| 3.14 | 9.8596 | 30.959144 |
| 3 | 9 | 27 |

Each operation amplifies the error of the last. In a 36-layer model generating 200 tokens, that's a
lot of amplification.

### Number formats, in the order you'll meet them

The ones that matter for inference are 16, 8 and 4 bit. FP64 is scientific computing; FP32 is
occasionally training, never inference.

A floating-point number has three parts:

- **Sign** — one bit, positive or negative
- **Exponent** — how big, roughly
- **Mantissa** — the precise value, scaled by 2^exponent

`FP8 E4M3` means 4 exponent bits, 3 mantissa bits, 1 sign bit.

**This is why floating-point beats integer for inference.** An integer format has only sign and
value. The exponent gives floating-point far more **dynamic range** — the spread between the
smallest and largest representable number. And inference depends on outliers: a few large activation
values carry disproportionate meaning. INT8 flattens them; FP8 keeps them.

> The book's instruction is unusually firm: **production inference should use floating-point
> formats.** Integer formats lack the dynamic range for quality-sensitive work. The impressive
> 1.58-bit integer quantizations you see on Hugging Face are for local inference on consumer
> hardware — not your deployments.

**Granularity** is the second dial — how many values share one scale factor:

| Level | One scale factor per | Quality | Overhead |
|---|---|---|---|
| **Tensor** | the whole QKV tensor | worst | lowest |
| **Channel** | each feature vector | better | some |
| **Block** | every N values in a vector | best | highest |

That's what the alphabet soup means: **MXFP8/MXFP4** ("microscaling") compute a scale factor every
**32** parameters. **NVFP4** goes to blocks of **16** plus a 32-bit global scale factor. Finer blocks
smooth over fewer outliers, so quality survives — at the cost of storing and applying all those
scale factors. Blackwell applies them in the Tensor Cores to claw the overhead back.

### The sensitivity ladder — the practical heart of 5.1

From least to most risky to quantize:

| | Component | Risk | Why |
|---|---|---|---|
| 1 | **Weights** (linear layers) | low | huge, individually unimportant — and ~99% of parameters |
| 2 | **Activations** | low–moderate | intermediate outputs |
| 3 | **KV cache** | moderate | **every later token reads it, so errors compound** |
| 4 | **Attention** (esp. softmax) | **high** | sensitive to dynamic range *and* each calculation builds on the last |

**Quantization is a spectrum, not a switch.** You choose precision *and* which components. The
moderate production recipe: FP8 (ideally MXFP8) on selected linear layers and activations, often the
KV cache too, and **leave softmax alone**. Early and late layers are often left at full precision
even though they're linear, because they're more sensitive.

Quantizing the KV cache is doubly valuable: it's not just faster, it means **more cache fits**, which
makes prefix caching and disaggregation more effective. More cache is more hits.

### Measuring the damage — three checks, and one is nearly free

| Check | What it does | Cost |
|---|---|---|
| **Perplexity** | give the model known text, measure how "surprised" it is | cheap, no generation |
| **Intelligence benchmarks** | MMLU, SWE-bench vs the original scores | moderate |
| **Custom evals** | your own task-specific suite | best signal |

In all three you want a difference **indistinguishable from noise** — and LLMs are
non-deterministic, so there is always noise. Run the original and the quantized model the same way
and compare.

> **Build the quality check before you quantize.** This is Chapter 1's eval argument arriving with
> teeth: without a baseline you cannot distinguish "30% faster and slightly different" from "30%
> faster and broken." Lab 05 includes the cheapest possible version — same prompts, temperature 0,
> diff the output.

---

## 5.2 Speculative decoding — spending your idle compute

The mechanism, in three steps:

1. A **speculator** proposes N draft tokens.
2. The **target model** validates them in one forward pass.
3. It accepts the valid prefix and generates one more itself.

**N+1 tokens per forward pass**, where N is how many drafts were accepted.

The sudoku analogy is the right intuition: solving is hard, **checking is easy**. Generating a token
requires reading all the weights; validating several candidates rides along on that same read.

**Which is why this works at all** — and why it connects directly to your Lab 04 data. Speculation
spends spare compute. You measured memory-bound behaviour all the way to batch 64, with compute
sitting idle. **That idle compute is exactly what speculation converts into tokens.**

It improves **TPS/ITL only. Never TTFT.** Prefill is already compute-bound; there's nothing spare.

Three factors set the payoff:

- **Draft token cost** — what a draft costs to produce
- **Draft sequence length** — how many you propose
- **Acceptance rate** — what fraction survive validation

**Aim for short, high-confidence sequences.** Acceptance decays with depth, and **one rejection
discards every draft after it.** A rejected token 3 wastes tokens 4–8 too.

What moves acceptance: **temperature** above all (a flatter distribution is harder to guess — which
is exactly the point you worked out back in Chapter 2 with the typo), and even subject matter.

**The hard limit:** speculation must be **dynamically disabled at high batch sizes**, because
verification needs compute that a large batch has already consumed. This is the clearest example of
the chapter's "techniques fight each other" warning — **speculation and throughput are opposed.**

### The four algorithms

| | How it drafts | Draft length | Use it when |
|---|---|---|---|
| **Draft-target** | a separate small model (≥10× smaller) | short | you want it working today, no training |
| **Medusa** | extra decoder heads fine-tuned onto the target | 2–4 | historical; inspired EAGLE |
| **EAGLE** | purpose-built model fed the target's *hidden states* | up to 8 | the general-purpose default, if you can train heads |
| **N-gram** | **no model at all** — a dictionary built from the input | 10+ | **code completion and revision** |

**EAGLE** is the clever one. An off-the-shelf 0.5B model was designed to be a decent standalone LLM,
not a good guesser. EAGLE is trained from scratch on three of the target's hidden states (early,
middle, late layers) — information a normal draft model never sees. Under 1B parameters, and it
attaches to the same PyTorch module as the target, so one forward pass runs both.

**N-gram** is the one you can try for free. No draft model, no training: during prefill the engine
builds a dictionary mapping a token to sequences that followed it **in the input**. During decode it
looks up the token just generated and proposes the stored suffix.

Which tells you its limitation exactly: **acceptance is only high when output resembles input.**
That's code completion, code revision, document editing — anywhere the model is largely echoing
structure back. On a general chat prompt it will do almost nothing.

> **Lab 05 design note:** this is why the n-gram test uses a *code* prompt. Running it on the
> generic benchmark prompt would show ~zero gain and teach you the wrong lesson.

---

## 5.3 Caching — the free one, and the one you owe from Lab 04

Every engine already does per-request KV caching. The win here is **re-use between requests.**

### Prefix caching, and the rule that governs it

Two prompts sharing an opening — "Weather in Lagos?" / "Weather in Tokyo?" — share the KV cache for
"Weather in". The second request skips prefill on those tokens.

**The rule that matters:** caching works from the **start of the sequence to the first token that
differs.** It stops there, permanently, for that request.

So this pair caches nothing at all:

```
"Today, weather in Lagos?"      ← first token differs
"Tomorrow, weather in Lagos?"   ← everything after is identical, and useless
```

**Therefore: put novel tokens as late in your context as possible.** System prompt, then documents,
then retrieved chunks, then the user's question. Get that order wrong and you throw the technique
away. This is why it's called *context engineering* and why it's a serving concern, not just a
prompting one.

Where it pays hugely: long system prompts (agents, RAG scaffolds, tool definitions), code context,
document Q&A, and **multi-turn chat** — where every turn replays the whole conversation, so savings
grow with each turn.

> This is also why pay-per-token APIs bill cache hits cheaper than misses. Same mechanism, their
> side of the fence.

**Why only prefixes?** Because models are autoregressive: a single novel token changes the internal
representation of everything after it, even if the text looks identical to you. Research tools
(**CacheBlend**, **LMCache**) attack mid-sequence re-use by correcting positional embeddings and
selectively recomputing — not production-default yet.

### Your Lab 04 mystery, answered

You logged a **0.0% prefix cache hit rate for the whole session**, while sending the *same prompt
every request* — which should have been near-100%. Three candidates, in order of likelihood:

1. **Metric names.** You've since fixed the script to accept the `_total` suffix. Most likely cause,
   and the cheapest to rule out: `curl -s 127.0.0.1:8000/metrics | grep prefix`.
2. **Block granularity.** vLLM caches in fixed blocks (16 tokens by default). A short prompt yields
   few complete blocks, so the hit rate is real but small — not zero.
3. **Not enabled.** Check your launch flags and the startup log.

Rule it out in that order. It costs one `curl` on a running server.

### Where to put the cache

Four tiers, descending bandwidth:

| | Where | Speed | Size |
|---|---|---|---|
| G1 | GPU VRAM | TB/s | 10s–100s of GB |
| G2 | CPU RAM | 10s–100s of GB/s | 100s of GB – TB |
| G3 | Local SSD | 5–10 GB/s | TB |
| G4 | Networked SSD | GB/s | 10s of TB |

This is a cache hierarchy, and you already know how to think about one: hot blocks high, cold blocks
low. **Dynamo's KVBM** moves blocks between tiers. And this is where Chapter 3's **Grace CPU** pays
off — NVLink-C2C makes G2 fast enough to be genuinely useful rather than a last resort.

### Cache-aware routing

Once you have replicas, routing by "which server is least busy" becomes wrong. A user mid-conversation
should go **back to the replica holding their cache.** A cache hit beats a less-loaded server.

> This is session affinity, and you know this pattern. The difference is that the "session state"
> is gigabytes of KV cache and the hit is worth hundreds of milliseconds of TTFT. Same shape,
> higher stakes. A G4 global cache is the alternative — every replica can eventually reach any
> cached sequence, and nothing is lost when a node cycles during autoscaling.

### Long context, defined honestly

> A sequence becomes "long context" when its KV cache is big enough to cause problems.

Usually past 32K / 64K / 128K depending on everything else. The structural problem: **with the KV
cache accounted for, attention scales linearly with sequence length, so attention becomes the main
consumer of VRAM** — the exact resource decode is starved of.

Three general mitigations, all of which you've now met: **FlashAttention** (fewer memory round
trips), **PagedAttention** (fixed-size pages, less fragmentation — *this is the mechanism behind
your 4.1% KV reading*, since pages are allocated for tokens actually used), and **chunked prefill**
(slice a long prompt so it interleaves with decode instead of stalling everyone).

---

## 5.4 Model parallelism — read this one, don't run it

Every frontier model is too big for one GPU. The sizing rule of thumb: **at FP8, one billion
parameters ≈ one gigabyte.** DeepSeek-V3.1 at 671B OOMs a single B200 instantly.

And weights are not the whole story. 4×B200 = 720 GB would *hold* DeepSeek's weights with nothing
left for cache — and **the KV cache often wants 80%+ of what's left after weights.** So a full
8-GPU node is the real minimum. That's your Lab 03 KV-wall finding, at frontier scale.

| | Splits | Best for | Drawback |
|---|---|---|---|
| **PP** Pipeline | layers across GPUs | multi-node only | poor latency and utilisation; avoid otherwise |
| **TP** Tensor | tensors *within* each layer | **low latency, single node** | all-reduce after every layer; unsuitable across nodes |
| **EP** Expert | whole experts of an MoE | **throughput** | routing tokens between GPUs |

**TP is the default** for multi-GPU. It splits every layer so the weight read and the matmul are
shared — more aggregate bandwidth, lower latency per user. The cost is an **all-reduce** after each
layer, which is why it needs NVLink and dies across InfiniBand.

**EP** gives each GPU whole experts. Tokens still move between GPUs, but you never gather a whole
layer's output, so communication is far lighter — which is why **EP scales to multi-node where TP
can't.** Many real deployments mix them: TP for attention, EP for the sparse MoE layers.

Multi-node recipes, straight from the book: dense → **TP8PP2** (TP inside a node, PP between).
MoE → **EP16** for throughput, or TP8PP2 for lower per-user latency.

> **Interview-ready version, since you can't run this on one GPU:** TP for latency within a node,
> EP for throughput on MoE and across nodes, PP only when forced. The reason is always the
> interconnect — and Chapter 3 told you NVLink beats InfiniBand by ~18×. Knowing *why* the recipe
> is the recipe is the part that's worth something.

And the discipline: **unless the model plus cache genuinely needs multiple nodes, don't.** Extra
nodes are usually better spent on more replicas.

---

## 5.5 Disaggregation — three ideas you already hold

It's the convergence of things you now know:

1. Prefill is compute-bound and sets TTFT; decode is memory-bound and sets TPS.
2. Specialisation beats generality.
3. You can split work across GPUs if you respect the interconnect.

Under heavy load, prefill and decode **compete** on the same GPU. So split them:

```
prefill engine  → builds the KV cache, emits token 1
                → ships the KV cache over the interconnect
decode engine   → generates every token after that
```

**Conditional disaggregation** is the production form: the request hits the *decode* engine first,
which handles prefill locally if the sequence is short or already cached, and only hands off when
it's worth it. Real traffic is mixed, so this beats always-disaggregating.

The second benefit is tuning: the two engines want **different configurations** — compute-bound
prefill wants lower TP than memory-bound decode.

**When to use it** — all three must hold:

- **100M–1B tokens/day**
- **≥100B parameter model**
- **prefill-heavy traffic** with long inputs

Fail 1 or 2 and you're buying hardware for nothing. Fail 3 and you'd do better adding replicas.

The textbook case: a frontier model in a code editor — enormous varied code contexts, mostly
prefill, huge volume.

> **You are three orders of magnitude from needing this**, and that's the correct thing to know
> about it. Also recall Chapter 3: Rubin's CPX is a dedicated prefill chip. NVIDIA is betting this
> split is permanent.

---

## What this means for Lab 05

Your Lab 04 baseline, which everything here gets measured against:

| users | TTFT p50 | tok/s/user | total tok/s |
|---|---|---|---|
| 1 | 36 ms | 149 | 146 |
| 32 | 132 ms | 136 | 3,627 |
| 64 | 144 ms | 123 | 5,901 |
| 128 | 1,651 ms | 123 | 6,029 |

Runnable on your one H100: **FP8 quantization**, **prefix caching**, **n-gram speculation**,
**chunked prefill**, and the **KV wall** test you still owe. Not runnable: TP (needs 2 GPUs),
EP (needs an MoE and more GPUs), disaggregation (needs multiple workers).

### One more thing about your cost miss

You predicted **$0.174/M** and measured **$0.323/M** — a 1.86× overshoot. Decompose it:

```
predicted                                $0.174/M
  swap in the price you actually paid     $0.264/M   ← 1.52x, from $2.90 → $4.40/hr
  then apply real throughput              $0.323/M   ← 1.22x
```

**60% of your cost miss was stale pricing, not stale performance.** Your performance model was
within 22%. That's a much better result than 1.86× suggests, and it's a lesson about which inputs
to a cost model actually need maintaining. (At 64 users you hit **$0.207/M** — and at Ori's $2.90
the same throughput would have been **$0.137/M**. The provider you can pay from Lagos is itself a
performance variable.)

---

## Words you just met

- **Post-training quantization** — converting finished weights to lower precision. The only kind you
  can do with someone else's open model.
- **Quantization-aware training** — training *at* the target precision. GPT-OSS (MXFP4), Kimi K2 (INT4).
- **Dynamic range** — spread between smallest and largest representable value. Why float beats int.
- **Mantissa / exponent** — precise value and magnitude. `E4M3` = 4 exponent bits, 3 mantissa.
- **Scale factor** — multiplier mapping low precision back to high.
- **Granularity** — how many values share one scale factor. Tensor < channel < block.
- **Microscaling (MXFP8/MXFP4)** — a scale factor every 32 values. **NVFP4** — every 16, plus a global one.
- **ModelOpt** — NVIDIA's post-training quantization toolkit; output works in all three engines.
- **Perplexity** — how "surprised" a model is by known text. The cheap quality check.
- **Speculator / target model** — the thing that guesses, and the thing that verifies.
- **Token acceptance rate** — fraction of drafts that survive. The number speculation lives on.
- **Draft-target / Medusa / EAGLE / N-gram** — the four speculation families.
- **Prefix caching** — re-using KV cache across requests that share an opening.
- **CacheBlend / LMCache** — research tools for *non-prefix* re-use.
- **KVBM** — Dynamo's KV Block Manager, moving cache between memory tiers.
- **G1–G4** — VRAM / CPU RAM / local SSD / networked SSD.
- **Cache-aware routing** — send a request to the replica that already holds its cache.
- **Chunked prefill** — slice a long prompt so it interleaves with decode.
- **PP / TP / EP** — pipeline / tensor / expert parallelism.
- **All-reduce** — the collective TP needs after every layer. Why TP wants NVLink.
- **TP8PP2 / EP16** — multi-node recipes for dense and MoE models.
- **Disaggregation** — prefill and decode on separate engines. **Conditional** = decide per request.

## Check yourself

1. Why does quantization improve TTFT *and* TPS, while speculative decoding improves only TPS?
2. You raise batch size from 8 to 128 and your speculation gains vanish. Why is that expected?
3. Order these by quantization risk and give the reason for the riskiest: linear layers, softmax,
   KV cache, activations.
4. These two prompt layouts differ only in token order. Why does one get a 95% cache hit and the
   other 0%?
5. Your traffic is 10M tokens/day on an 8B model. Which of the five techniques in this chapter
   should you *not* be considering, and what's the single sentence that rules them out?
6. Why can Expert Parallelism cross nodes when Tensor Parallelism can't?

## Your measurement

Lab 05, 23 Dec 2026 · vLLM 0.35.0 · 1× H100 SXM 80GB · 32 users · 200 output tokens · thinking off.
Token counts corrected from the server's own counter (see the n-gram line). Each technique is compared
with a control that sends the same prompt.

| Technique | Control | TTFT p50 | tok/s/user | total tok/s | Δ total | quality |
|---|---|---|---|---|---|---|
| baseline (bf16) | — | 99 ms | 134 | 3,867 | — | — |
| + FP8 | baseline | 80 ms | 190 | 5,479 | **+42%** | 3/8 identical, 4/8 reworded but correct, 1/8 cut off in both |
| + prefix caching | baseline | 80 ms | 134 | 3,945 | +2% | lossless |
| + n-gram (prose) | baseline | 59 ms | 115 | 3,460 | **−11%** | lossless |
| code baseline | — | 189 ms | 128 | 3,538 | — | — |
| + n-gram (code) | code baseline | 105 ms | 206 | 5,836 | **+65%** | lossless |
| long-prompt baseline | — | 167 ms (p95 1,132) | 51 | 1,519 | — | — |
| + chunked prefill (2,048) | long baseline | 182 ms (p95 830) | 52 | 1,534 | +1% | lossless |

- **TTFT is noise at this scale.** An identical baseline rerun gave 66 ms vs 99 ms (−34%), while
  throughput moved 3% and ITL 0%. None of the TTFT p50 deltas above are real; throughput and ITL are.
- Predicted FP8 gain (book says 30–50%): **+40%** · measured: **+42% total, +43% per user, ITL −31%**
- Prefix cache hit rate, finally: **0%** · TTFT improvement: **none**. vLLM 0.35 caches in
  **64-token blocks** (397,312 tokens ÷ 6,208 blocks) and the prompt is 36 tokens, so there is never
  a full block to reuse. This is also why Lab 04 read 0.0%. A real test needs a shared prefix well
  over 64 tokens.
- N-gram acceptance on **code**: **20.7%** (40,989 of 197,745 drafted) · on **generic** prose: **0.1%**
  (482 of 395,680). On prose every step still drafts and verifies ~5 tokens and throws them away,
  which costs 14% per user.
- **Chunks are not tokens.** bench.mjs counted streamed chunks; with speculation each chunk carries
  every accepted token, so the raw run read n-gram on code as −18%. The server counted 80,000 tokens
  against bench's 39,725 (×2.01). Fixed in bench.mjs (`stream_options.include_usage`).
- Chunked prefill: TTFT p95 **−27%**, p50 +9%, throughput +1%. It helps the tail, not the median.
- KV wall: 128 users with long prompts → peak KV **83.6%**, `running` reached **128**, waiting
  peaked at 113, **0 preemptions**. The wall was not hit: prompts were 2,410 tokens (not ~3,160) and
  answers stopped at ~172 tokens (not 600), so ~2,580 tokens per sequence and ~152 would fit. The
  waiting queue and the 6.9 s TTFT p95 were the burst of 128 prompts queueing for prefill.
- Quality: FP8 vs bf16 at temperature 0, outputs identical? **No, but equivalent** on 8 prompts:
  primes, Fibonacci and Ouagadougou identical; sheep, French and the one-sentence answer reworded
  but correct; an invented JSON continuation differs; 847 × 263 still thinking at 2,000 tokens in
  both, though both had reached 222,761. A floor, not an eval.
- GPU hours: 0.72 · spend: $3.19 ($3.18 GPU + $0.01 disk, from billing) · **best $/M achieved: $0.209** (n-gram on code) · $0.223 (FP8,
  general) · baseline $0.316, at $4.40/hr
