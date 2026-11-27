# Start here

**You only need this one file.** It gets rewritten each stage. Everything else opens when this says so.

---

## Stage 3 — Ch 4 (Software) read · Lab 04 is the first one that costs money

| Open it | When | What it is |
|---|---|---|
| **`notes/ch04-software.md`** | now | The chapter, plus the one sentence in it that explains why the whole inference-engine industry exists |
| **`labs/lab-04-vllm/prediction.md`** | **before renting anything** | Predictions from Labs 02–03. Commit it, then you can't move the goalposts |
| **`labs/lab-04-vllm/README.md`** | then | The runbook: rent, serve, measure both sides, destroy |
| `labs/lab-03-spec-sheet/README.md` | if its assignments are still open | Especially #7, the H200 bet — it's carried into `prediction.md` now |

### 1 · Read `notes/ch04-software.md` — *35 min*

Three things past the book:

- **`torch.compile` can't fuse plugin kernels.** The book says it in passing. Follow it through and
  it's the structural reason vLLM, SGLang and TensorRT-LLM exist at all: the best LLM kernels are
  handwritten plugins, PyTorch can't optimise across them, so somebody has to hand-assemble the
  combination.
- **Kernel fusion, FlashAttention and arithmetic intensity are one idea at three zoom levels.** All
  three are "don't make a memory round trip you don't need." FlashAttention is just fusion taken to
  the limit on the operation where it pays most.
- **The engine comparison table is Chapter 1's constraint principle as a product landscape.** vLLM
  accepts anything and performs well; TensorRT-LLM accepts less and performs best. Not an accident
  of effort — the same tradeoff you've tracked since Chapter 1.

Plus a naming trap worth knowing before you read any tutorial: TensorRT-LLM **V0** is a TensorRT
plugin, **V1** is standalone PyTorch with no TensorRT in it at all.

### 2 · Fill in `prediction.md` — *20 min, $0*

**Do this before the instance exists.** Every number comes from Labs 02 and 03, which are free.
Then commit it. A measurement against a recorded prediction is worth several times a blind one, and
if you measure first you'll rationalise whatever you see.

### 3 · Lab 04 — *2–3 hours, ~$6–10*

```bash
vllm serve Qwen/Qwen3-8B --max-model-len 4096 --max-num-seqs 64 --port 8000
```

Deliberately the model you already measured at **21 tok/s** through OpenRouter. Now it's yours.

The new tool is `watch-metrics.mjs`, which polls vLLM's `/metrics` while your Lab 01 harness runs.
That gives you three numbers a client can never see:

- **`waiting`** — requests queued. **This finally separates queue time from compute time** — the
  ambiguity that made the OpenRouter run read as 19 seconds of TTFT.
- **`running`** — how many are actually in the batch.
- **`KV %`** — cache utilisation. **This is Lab 03's wall under test.** Watch for `waiting` climbing
  while `running` plateaus.

Experiments 2 and 3 in the README are the ones that matter. Experiment 2 tests whether the KV cache
wall really arrives where the arithmetic said it would.

**Cost discipline:** decide every experiment before you launch. The GPU is only for things that need
the GPU — write scripts and read output with the pod terminated. Then **terminate, not stop**, and
log the hours in `benchmarks/spend.csv`. A forgotten H100 is $70 a day.

### 4 · Write it up

**"I rented an H100 to find out what a shared API was hiding."** Prediction made in public,
measurement that tests it, and the OpenRouter number as a foil. Whether you were right matters far
less than that you called it first.

---

## Then: Chapter 5

The techniques chapter — quantization, speculative decoding, KV cache re-use, parallelism,
disaggregation. All five are things you can now *switch on and measure* on a server you control,
which is why Chapter 4 came first. Say the word when you've read it.

---

## Still open

- [ ] Lab 03 assignments (the H200 bet now lives in `prediction.md`)
- [ ] The `TODO` in `bench.mjs` — percentage-under-target TTFT
- [ ] A non-reasoning baseline run (`gpt-4o-mini` came back `n=0`)
- [ ] Posts: "TPS is not one number" · "The number that explains LLM serving is 295" ·
      "The fastest GPU is rarely the cheapest". Three owed — one post with three sections counts.

---

## Things worth knowing

**Read the chapter before my note, always.** The notes assume you've just read it and go past it.

**Don't look up unknown terms mid-chapter.** Kiely usually defines them a few pages later; Appendix A
has all of them. Underline and move on.

**The labs are the course.** Reading is ~90 minutes a stage. Understanding comes from the terminal.

**Tell me when something is too dense, too thin, or uses a word I haven't been given.** That feedback
has improved every note — and your "what's fp8" question caught a real bug in Lab 02.

---

## Where you are

- [x] **Ch 0–1** · Lab 01 — latency harness. Skew, per-metric sample size, the concurrency trade
      priced at 5.1×, and the reasoning-model TTFT bug.
- [x] **Ch 2–3** · Labs 02–03 — roofline, batch-296, FlashAttention's 33× swing, $/M tokens,
      and the KV cache wall at ~35% of the batch you need.
- [ ] **Ch 4–5** · Labs 04–05 — **first GPU spend** ← you are here
- [ ] **Ch 6–7** · Labs 06–07
- [ ] Capstone

No dates. The order is what matters.
