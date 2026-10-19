# Ch 0 — Inference

*Read the chapter first (it's short). Then read this. This note doesn't summarize the chapter —
it explains the machinery underneath it, which the book doesn't get to until Chapter 2.*

---

## What actually happens when you press enter

Forget the three-layer diagram for a moment. Here is the physical event.

A model — say Llama 3.1 8B — is a file full of numbers. Around 8 billion of them, each stored in
2 bytes, so **roughly 16 gigabytes of numbers**. These numbers are called *weights*, and they are
the entire model. There is nothing else. No lookup table, no stored text, no database. Just 16 GB
of numbers sitting in the GPU's memory.

When you send a prompt, this happens:

1. Your text is chopped into **tokens** — roughly word-fragments. "Inference engineering" might
   become `["In", "ference", " engineering"]`. Call it ~4 characters per token as a rule of thumb.
2. The GPU runs those tokens through the weights. Every weight. All 16 GB of them get pulled out of
   memory and multiplied against your data. This single pass is called a **forward pass**.
3. Out the other end comes **one token**. One word-fragment.
4. To get the second token, the GPU appends that new token to your prompt and does the whole thing
   again. All 16 GB, read again.
5. Repeat, once per token, until the model emits a stop signal.

Read step 4 again, because it's the part that surprises everyone: **generating a 500-token answer
means reading the model's full weights out of memory 500 times.** Not once. Five hundred times.

That one fact explains almost everything else in this book.

---

## The number that reframes the whole field

Let's put real hardware behind it. An NVIDIA H100 — the standard datacenter GPU right now — has
two relevant specs:

- **Memory bandwidth: ~3.35 TB/s.** How fast it can pull numbers out of its own memory.
- **Compute: ~989 TFLOPS.** How fast it can do arithmetic on those numbers.

Now take a 7B model at 2 bytes per weight — 14 GB — and generate one token for one user:

| | Time |
|---|---|
| **Reading the 14 GB of weights** | 14 GB ÷ 3.35 TB/s = **4.18 ms** |
| **Doing the arithmetic** | 14 GFLOP ÷ 989 TFLOPS = **0.014 ms** |

The GPU spends **4.18 milliseconds fetching numbers and 0.014 milliseconds using them.** It is
296 times slower at getting the data than at computing on it. The expensive math units you paid
$30,000 for are **idle 99.7% of the time**, waiting on the memory bus.

This is what people mean when they say decoding is **memory-bandwidth-bound**. The bottleneck is
not thinking. It's fetching.

It also gives you a hard ceiling: 1 ÷ 4.18 ms = **239 tokens/second, maximum, for one user on one
H100**, no matter how clever your software is. Physics, not engineering. Any vendor quoting faster
than that for a single user of a 7B model is either using a smaller number format, more GPUs, or
counting something else.

> **A way to feel it:** imagine answering a question by re-reading an entire 500-page manual, then
> writing down exactly one word. Then re-reading all 500 pages to write the second word. You are
> not slow because you think slowly. You're slow because of all that page-turning.

---

## Why the two halves of a request behave completely differently

Notice that step 2 above (chew through the prompt) and step 4 (produce token after token) are not
the same job. They have names:

**Prefill** — processing your entire input prompt. Here's the trick: all your prompt's tokens can
go through the model *at the same time*, because they all already exist. So you read the 14 GB
once and do the arithmetic for 1,000 tokens at once.

Same table, run the numbers for a 1,000-token prompt:

| | Time |
|---|---|
| Reading the weights (still once) | **4.18 ms** |
| Arithmetic for 1,000 tokens | 1000 × 0.014 = **14.2 ms** |

Now the math takes *longer* than the fetching. The bottleneck has flipped. Prefill is
**compute-bound** — the math units are actually the limit, which is what you'd naively expect a
computer to be like.

**Decode** — producing output tokens one at a time. Can't be parallelized, because token 5 depends
on token 4 having been generated. So it's back to 4.18 ms of reading for 0.014 ms of math.
Memory-bound.

**One request runs on what are effectively two different machines**, one after the other:

| | Prefill | Decode |
|---|---|---|
| What it does | Digests your prompt | Writes the answer |
| Can it parallelize? | Yes — all prompt tokens at once | No — strictly one at a time |
| What limits it | Arithmetic (compute) | Memory bandwidth |
| What you measure | **TTFT** (time to first token) | **TPS** (tokens per second) |
| Gets slower when... | Your prompt is longer | Your answer is longer |

The crossover, for the model above, is around 300 tokens: below that you're memory-bound, above it
compute-bound. This is *the* structural fact of inference engineering, and it's why the two metrics
Chapter 1 makes you measure (TTFT and TPS) are two metrics rather than one. They're measuring two
different bottlenecks on two different pieces of hardware inside the same chip.

---

## Now the six techniques stop being a list

Chapter 0 gives you six named optimizations. Presented as a list, they look like six unrelated
tricks you have to memorize. They aren't. **Five of the six are the same idea:** the memory bus is
the bottleneck, so either read less or get more value out of each read.

**Batching** — *get more value per read.* You're pulling 14 GB out of memory anyway, and the math
units are 99.7% idle. So serve 32 users' tokens in that same read. The arithmetic goes from 0.014 ms
to 0.45 ms — still nowhere near the 4.18 ms of reading. **32 users cost you almost exactly what 1
user cost.** That is why throughput is nearly free and why your Lab 01 sweep showed total TPS
quadrupling as concurrency rose. It's also why each individual user got *slower*: they're now
sharing a read, waiting their turn in the queue, and the arithmetic isn't quite free.

**Caching (KV cache re-use)** — *don't redo work.* Two users asking about the same 2,000-token
document share a prefix. The prefill work for that prefix is identical. Cache it, skip it, and the
second user's TTFT collapses.

**Quantization** — *read less.* Store each weight in 1 byte instead of 2. The model is now 7 GB,
not 14. Reading it takes 2.09 ms instead of 4.18. **You just doubled your token rate by making the
numbers less precise.** The cost is accuracy, which is why Chapter 1 insists you have evals before
you start — you need a way to detect the damage.

**Speculation** — *get more tokens per read.* Use a small fast model to guess the next 4 tokens,
then have the big model check all 4 in a single forward pass (checking is parallelizable, the same
way prefill is). If the guesses were right, you got 4 tokens for the price of one read. If wrong,
you throw them away and lost a little. Works because the big model's math units were idle anyway.

**Parallelism** — *split the read across more memory buses.* Put half the weights on GPU A and half
on GPU B. Each reads 7 GB instead of 14, simultaneously. You've bought bandwidth by buying GPUs,
minus whatever the two chips spend talking to each other.

**Disaggregation** — *stop making the two machines share.* Prefill is compute-bound; decode is
memory-bound. Running both on the same GPU means whichever is running leaves the other's resources
idle, and a long prefill blocks decoding for everyone in the batch. So run them on separate pools
of GPUs that scale independently. The cost is that the KV cache has to be shipped from the prefill
machine to the decode machine — which is why this only pays off at scale.

Six techniques, one bottleneck. If you remember nothing else from Chapter 0, remember that.

---

## The three layers, in plain terms

With that grounding, the chapter's structure makes more sense:

**Runtime** — making one model on one GPU as fast as physics allows. This is where all six
techniques live, plus the software stack that implements them (CUDA at the bottom, PyTorch above
it, and an *inference engine* — vLLM, SGLang, or TensorRT-LLM — on top, which is the thing you
actually run in production). Chapters 2–6.

**Infrastructure** — keeping it fast and available across many GPUs, regions, and cloud providers.
Kiely's useful observation is that this problem *changes shape* as you grow:

- Early: **autoscaling.** When do you add a replica, and how fast can you? (Slower than you'd like:
  a replica has to load 16+ GB of weights before it can serve anything. That's a *cold start*, and
  it's Chapter 7's hard problem.)
- Around a few hundred GPUs: **capacity.** You cannot physically get enough GPUs in one region, so
  you spread across regions and providers — not for redundancy, but because the inventory isn't
  there.
- Large: **unification.** All that scattered capacity has to act like one pool, or you get silos —
  one cluster starving while another sits idle.

**Tooling** — what abstraction you hand engineers. One extreme: send weights, get an API, no
control. Other extreme: raw compute and networking primitives, total control, slow going. The
answer is in the middle, and where exactly is a product judgment.

---

## Words you just met

Written plainly, because they'll recur constantly:

- **Weights / parameters** — the billions of numbers that *are* the model. "8B" means 8 billion.
- **Token** — a word-fragment, roughly 4 characters. Models read and write in these, not words.
- **Forward pass** — one trip of data through all the weights. Produces one token (per sequence).
- **Prefill** — processing the input prompt. Parallel, compute-bound, sets TTFT.
- **Decode** — generating output tokens one at a time. Sequential, memory-bound, sets TPS.
- **KV cache** — intermediate results from prefill, kept in GPU memory so that generating token
  501 doesn't require re-processing tokens 1–500 from scratch. It grows with conversation length,
  and it competes with the weights for space. You'll meet it properly in Chapter 5.
- **Memory bandwidth** — how fast a GPU reads its own memory. The real currency of inference.
- **Inference engine** — the server software (vLLM, SGLang, TensorRT-LLM) that implements batching,
  caching, and the rest. You will spend Week 3 inside one.
- **Cold start** — the delay when a fresh replica has to load gigabytes of weights before serving.

---

## Check yourself

If you can answer these without looking up, Chapter 0 has done its job:

1. Why does a 500-token answer take roughly 500 times longer than a 1-token answer, while a
   2,000-token *prompt* doesn't take 2,000 times longer than a 20-token one?
2. Your GPU's compute units are idle 99% of the time during decode. Name three different techniques
   that exploit exactly that fact, and say what each one does with the idle capacity.
3. You halve your model's precision from 2 bytes per weight to 1. Roughly what happens to
   tokens/second, and what's the thing you must measure to know whether you got away with it?

*(Answers are in the sections above — go find them rather than asking me. That retrieval is the
part that makes it stick.)*

---

## Questions I'm carrying into later chapters

- The KV cache grows with every token and lives in the same memory as the weights. At what
  conversation length does it start crowding out the model itself? *(Ch 5.3)*
- Disaggregation requires shipping the KV cache between machines over a network. How big is it
  actually, and when does that transfer cost more than the win? *(Ch 5.5)*
- Why can dedicated deployments reach four nines of uptime when the big shared APIs sit at two,
  given the dedicated setup has *fewer* machines to fail over to? *(Ch 7.3)*

---

## Your measurement

> Ground rule: no chapter note without a number you produced yourself.

After Lab 01, come back and fill in: **on the endpoint I tested, my measured tokens/second was
____, against a theoretical single-user ceiling of ____ for that model and GPU.** The gap between
those two numbers is the entire subject of this book.
