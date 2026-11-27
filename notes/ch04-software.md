# Ch 4 — Software

*Read the chapter, then this. This is the chapter where you stop reasoning about physics and start
choosing tools — and Lab 04 is where you run one.*

---

## The shape of the chapter

Four levels, each built on the one below:

```
Dynamo              orchestrate many engines across many nodes     (4.4)
  Inference engines vLLM · SGLang · TensorRT-LLM                   (4.3)
    Frameworks      PyTorch, transformers, safetensors             (4.2)
      CUDA          kernels, the actual GPU code                   (4.1)
```

**Almost all inference engineering happens at the top two levels.** Configuring engines and
orchestrating them. You will likely never write a CUDA kernel. But you need a working model of the
bottom two, because that's where the performance you're configuring actually comes from.

One structural fact first, because it explains the whole stack: **hardware moves yearly, software
moves weekly.** Running a model on its release day often means installing nightly builds of your
whole dependency chain. That mismatch — slow silicon, fast software — is why so much of the industry
lives in this chapter.

## CUDA, demystified

Kiely gives you the only definition you need: whenever you read **"CUDA kernel," read "a piece of code written for NVIDIA GPUs."** That's it.

More precisely, CUDA is four things:

| | |
|---|---|
| **Kernel** | a function that runs in parallel on the GPU |
| **Graph** | a DAG of kernels, so a repeated sequence can be launched as one unit |
| **Driver** | the low-level interface to the hardware |
| **Runtime** | the API you call to launch kernels and manage memory |

**CUDA is not a language.** You write C++ and compile it with `nvcc`, which splits the result into CPU code and GPU code.

### You don't start from scratch

There's half a century of prior art:

- **BLAS** (1970s, Fortran) — a specification for linear algebra operations.
- **cuBLAS** — BLAS implemented for CUDA. Prebuilt kernels for the standard operations.
- **GEMM** (General Matrix-Matrix Multiplication) — the single most-used operation in inference. Every
  linear layer is a GEMM, and from Chapter 2 you know linear layers are most of the model.
- **cuDNN** — neural-network-specific primitives.
- **CUTLASS / CuTe** — template libraries for writing your *own* high-performance kernels at a higher
  level of abstraction. FlashAttention 3 is built on CUTLASS.
- **FlashInfer** — a library of attention and sampling kernels specifically for LLM inference.

### Kernel selection, and a lock-in problem

You will rarely write kernels. You may well *choose* them.

The thing to internalise: **kernels are welded to specific hardware.** They hard-code values based on
a GPU's memory bandwidth and the number and layout of its Tensor Cores. A kernel tuned for an H100
won't exploit a B200's extra memory; a B200 kernel may not even run on Hopper.

The book's example is worth sitting with. DeepSeek released **DeepGEMM** — faster FP8 matrix multiplication kernels for Hopper. You can drop it in as a plugin and speed up one specific step.
But then you want to upgrade to a B200, and your options are: swap the kernel back out, wait for
someone else to add Blackwell support, or port it yourself.

**That's dependency risk at the kernel level.** You've managed this shape of problem before — a
hand-optimised component that ties your upgrade path to a third party's roadmap. The novelty is only
that the "component" is forty lines of GPU assembly and the "upgrade" costs six figures.

### Kernel fusion is Chapter 2 wearing different clothes

The book's toy example: two kernels, `multiply_by_2` then `multiply_by_3`.

```
read [1,2,3] → ×2 → write [2,4,6] → read [2,4,6] → ×3 → write [6,12,18]
```

Steps 3 and 4 are a pointless round trip to memory. Fuse them into one `multiply_by_6` kernel:

```
read [1,2,3] → ×6 → write [6,12,18]
```

Half the memory traffic. And from Chapter 2 you know exactly why that matters during decode:
**memory traffic is the currency.** Nothing else was ever the constraint.

The production version of this pattern is **matmul + add bias + activation**, fused into one kernel.
There the arithmetic is identical either way — only the round trips disappear. So the fused version does the same work while moving a fraction of the bytes, which is precisely "raise the arithmetic intensity."

Which means these three things you've met separately are one idea at three zoom levels:

| | What it fuses | Memory saved |
|---|---|---|
| **Kernel fusion** | two adjacent operations | one round trip |
| **FlashAttention** | the whole attention algorithm | 138 MB → 4.2 MB (33×) |
| **Arithmetic intensity** | — | the metric that measures the saving |

FlashAttention isn't a different technique from kernel fusion. It's kernel fusion taken to its limit, on the operation where it pays most.

## PyTorch, and the sentence that explains the engine market

PyTorch is Python for tensor operations. **autograd** computes gradients automatically, which is what makes it the training standard. **`torch.compile`** targets a specific GPU and does automatic kernel
selection and fusion, which is what makes it useful for inference.

Then the book drops this, almost in passing:

> `torch.compile` can't fuse plugin kernels like DeepGEMM, FlashAttention, or custom kernels. This
> limits its utility for LLM inference, where most kernels are custom.

**That one limitation is the reason section 4.3 exists.** Follow it through:

1. For LLMs, the fastest kernels are handwritten plugins.
2. PyTorch's compiler can't optimise across a plugin boundary.
3. So *somebody* has to hand-assemble the right combination of kernels, schedulers, and memory
   layouts for each architecture on each GPU.
4. That somebody is vLLM, SGLang, or TensorRT-LLM.

If `torch.compile` could fuse plugins, the inference engine market would be a fraction of its size.
It can't, so there's a whole industry layer. `torch.compile` remains useful where the kernels *aren't*
custom: unusual architectures, long chains of small lightweight operations.

### File formats, briefly

**safetensors** (Hugging Face) is the default for weights. Two reasons it won:

- **Safety** — a generic `.bin` is a pickle and can execute arbitrary Python when you load it.
  safetensors holds tensor data and nothing executable. You are downloading gigabytes from strangers;
  this matters.
- **Speed** — memory-mapped, so loading doesn't allocate the whole file up front.

**ONNX** bundles weights *and* the execution graph, which makes it portable across hardware. The
industry is drifting away from it for LLMs: people now go PyTorch → inference engine directly,
shipping weights as safetensors and skipping the intermediate representation. ONNX Runtime and
TensorRT are still strong for image and video models.

**transformers / diffusers** are reference implementations for learning and adapting — **not for
production**. What everyone actually uses them for: `config.json` (which your Lab 02 and Lab 03
tools read) and the weight-download utilities.

## The three engines

| | vLLM | SGLang | TensorRT-LLM |
|---|---|---|---|
| Performance | Good | Good | **Best** |
| Ease of use | **Easy** | **Easy** | Hard |
| Model support | **Most** | **Most** | Some |
| Hardware | **GPU + TPU** | NVIDIA, AMD | NVIDIA only |
| License | Apache 2.0 | Apache 2.0 | Apache 2.0 |
| Command | `vllm serve` | `sglang.launch_server` | `trtllm-serve` + `config.yaml` |

All three give you continuous batching out of the box, plus quantization, speculative decoding,
prefix caching, parallelism and disaggregation.

**That table is Chapter 1's constraint principle showing up as a product landscape.** "The more constraints you can introduce, the better performance you can achieve" — vLLM accepts almost any
model on almost any hardware (few constraints, good performance). TensorRT-LLM accepts a narrower set on NVIDIA only (more constraints, best performance). The ranking isn't an accident of engineering effort; it's the same tradeoff you've been tracking since Chapter 1.

**vLLM** has the largest share by a wide margin — more GitHub stars than the other two combined. Broadest support, day-zero for nearly every open model, `pip install`-able with official Docker images. Use it when you want a good server up fast, for Omni (multimodal) models, or on smaller and older GPUs where TensorRT-LLM buys little.

**SGLang** came out of LMSYS, is the engine of choice at xAI, and has risen alongside DeepSeek and Qwen. It pairs a fast backend with a flexible frontend language, so you can deeply customise one component without rewriting the rest. Heavy investment in large multi-node MoE serving (GB200 NVL72). SGLang Diffusion covers image and video.

**TensorRT-LLM** wins on performance because NVIDIA's own engineers write its kernels, some of them closed-source, with first support for new architectures and NVIDIA-specific formats like NVFP4.

> **A naming trap that will bite you.** TensorRT-LLM **V0** (`0.X.Y`) is a plugin for TensorRT.
> **V1** (`1.X.Y`, summer 2025) is a standalone PyTorch-based package with *no TensorRT dependency
> at all*. Same name, different architecture. Always check which one a tutorial or deployment is
> using.

Baseten uses all three and reaches for TensorRT-LLM most. The book's advice is to know all three and choose per deployment.

## Dynamo

**NVIDIA Dynamo** sits *above* the engines — it uses vLLM, SGLang or TensorRT-LLM as backends and orchestrates them at scale. Three things it provides, all of which are Chapter 5 topics:

- **KV cache re-use with prefix-aware routing** — route a request to the worker that already holds its prefix. (Not just caching: *routing* based on the cache.)
- **Disaggregation** — prefill and decode on separately scaling pools.
- **Multi-node parallelism** — one model replica across two or more nodes, usually Expert Parallelism.

The feature worth noticing: **an SLA-based planner that scales prefill and decode workers independently against TTFT and TPS targets you define.** That is autoscaling driven directly by the two metrics you've been measuring since Lab 01 — and it only works because prefill and decode are separable, which is the fact Chapter 2 established.

And the honest caveat, which the book states plainly: **below a certain scale Dynamo is overhead you don't need.** If you haven't got enough volume for disaggregation and cache-aware routing to pay for
themselves, use an engine directly. "The more scale you have, the more techniques are available to you" — so pick techniques your scale can afford.

## 4.5 — Benchmarking, where you already have form

This section will feel familiar, because you've been learning it the hard way.

**The best benchmark is shadowed production traffic** — copy real requests onto the test system. If you can't, you must match production on four dimensions:

| Dimension | Why it changes results |
|---|---|
| **Sequence lengths** (ISL/OSL) | input length sets TTFT and KV memory; output length sets total time |
| **Volume and pattern** | batching and queueing depend on concurrency. **Add jitter** — real traffic isn't a metronome |
| **Request contents** | the actual text drives cache hit rate and speculative-decoding acceptance |
| **Input parameters** | temperature, reasoning effort — set them to production values |

That third row is your reasoning-token discovery, generalised: **the content of the request changes
the performance of the system**, so a benchmark with unrealistic prompts measures a system you don't have.

Standard tools: **SGLang genai-bench**, **NVIDIA GenAI-Perf**, **Locust** for general load testing.
And a neat trick — use **eval datasets** (MMLU, gsm8k, HumanEval, SWE-bench) as your benchmark
inputs. They're realistic *and* they double as a quality check that your optimizations haven't made
the model dumber.

### The tips, and which you've already paid for

- **Send enough traffic.** Run it multiple times and average. *(You learned this: three runs, three
  different P99s at n=40.)*
- **Baseline first, before any optimization.**
- **Keep the configuration consistent.**
- **Test each optimization individually and collectively.** Some fight each other — the book's
  example is speculative decoding with large batch sizes.
- **One variable at a time.** *(You broke this: changing the harness and the mock server together
  made a 33% throughput difference unattributable.)*

### Profiling vs benchmarking

> A benchmark says "P90 TTFT is 350 ms." A profiler says where those 350 milliseconds went.

Benchmarking tells you *how* your system performs; profiling tells you *why*. Most inference engineers don't profile — if you're configuring TensorRT-LLM, your loop is configure-and-benchmark and a profiler would be extraneous. You profile when you're contributing to an engine, writing your own PyTorch service, or working at the edge of a new modality.

Tools: **PyTorch Profiler** (easy, step-by-step CPU/GPU/memory), **Nsight Systems** (system-wide
across GPUs and interconnects), **Nsight Compute** (one kernel in depth).

---

## Words you just met

- **CUDA kernel** — a piece of code written to run on NVIDIA GPUs. That's the whole definition.
- **nvcc** — the compiler that splits C++ into CPU and GPU code.
- **CUDA graph** — a DAG of kernels launched as one unit, to cut launch overhead.
- **BLAS / cuBLAS** — linear algebra spec, and its CUDA implementation.
- **GEMM** — matrix-matrix multiply. The workhorse; every linear layer is one.
- **cuDNN** — neural-network primitives for CUDA.
- **CUTLASS / CuTe** — template libraries for writing your own fast kernels. FlashAttention 3 uses CUTLASS.
- **FlashInfer** — a kernel library specifically for LLM inference.
- **DeepGEMM** — DeepSeek's FP8 GEMM kernels for Hopper. The lock-in cautionary tale.
- **Kernel fusion** — merge adjacent kernels to skip a memory round trip.
- **torch.compile** — PyTorch's inference compiler. Cannot fuse plugin kernels; hence inference engines.
- **autograd** — automatic gradients. Why PyTorch owns training.
- **safetensors** — weights-only format, no executable code, memory-mapped.
- **ONNX** — weights plus execution graph, portable across hardware.
- **Inference engine** — vLLM / SGLang / TensorRT-LLM. The thing you actually run in production.
- **Continuous (in-flight) batching** — weave requests into a running batch token by token.
- **Dynamo** — NVIDIA's orchestration layer above the engines, for scale.
- **Shadowing** — copying real production requests onto a test system.
- **ISL / OSL** — input and output sequence length.
- **Profiling** — where the milliseconds went, as opposed to how many there were.

## Check yourself

1. Someone says "we'll just use `torch.compile` instead of vLLM." What's the specific technical
   objection, and which models would make them right?
2. Explain kernel fusion to someone who has read Chapter 2, in one sentence, using the word
   "memory."
3. You adopt DeepGEMM for a 15% speedup on Hopper. What have you just added to your upgrade path?
4. Why does TensorRT-LLM beat vLLM on performance *and* lose to it on model support? Name the
   principle from Chapter 1.
5. A colleague benchmarks with 200-token prompts; production prompts average 4,000 tokens. Name
   three numbers that will be wrong, and say which direction each is wrong in.

## Your measurement

**Lab 04 is the first lab that costs money.** Fill in `prediction.md` before you rent anything, then:

*Measured 2026-11-27 · vLLM 0.34.0 · PyTorch 2.14.0+cu130 · RunPod secure cloud*

- Model: `Qwen/Qwen3-8B` · GPU: H100 SXM 80GB HBM3 · `--max-num-seqs`: 64 · context: 4096
- Measured perceived TPS p50: **131.7** tok/s at c=32, **149.3** at c=1 *(ceiling 205 · OpenRouter gave 21)*
- Measured total TPS at concurrency 32: **3,782** tok/s (5,901 at c=64)
- `running` plateaued at: **64**, which is the `--max-num-seqs` cap, not memory · `waiting` began climbing at concurrency: **128**
- Peak KV cache usage: **4.1 %**. The wall did **not** arrive: ~250-token requests barely touch a
  paged cache. vLLM's own startup log says 397,312 tokens fit, so **~97 sequences at 4,096** against
  Lab 03's 105.
- Client TTFT mean 116.8 ms − server TTFT mean 97.6 ms = **19 ms of HTTP/front-end overhead**.
  Same box, so no network. vLLM starts its TTFT clock when the request arrives, so server queue time
  is already *inside* the server number. Use the means: they are exact (sum ÷ count), while the
  server percentiles are interpolated from coarse histogram buckets. Server p95 came out *above*
  the client's, which is impossible.
- Queue at c=128: TTFT p50 144 → 1,651 ms while per-user TPS held at 123. **~91 % of TTFT was waiting.**
- Prefix cache hit rate: not run (log shows 0.0 % all session) · TTFT improvement: not run
- GPU hours: ~2.7 · spend: ~$11.80 at $4.40/hr *(predicted $2.90/hr: that was Ori's price, not RunPod's)*
- **Biggest miss between prediction and measurement, and why:** peak KV usage, 85 % predicted vs
  4.1 % measured. I modelled every sequence as if it held a full 4,096-token context; PagedAttention
  only allocates what's actually used. Runner-up: I predicted batch 32 would be compute bound. It's
  memory bound until ~296, and the sweep proves it: 1 → 64 users gave 40× the throughput for
  −18 % per-user speed.

Full table in [`labs/lab-04-vllm/prediction.md`](../labs/lab-04-vllm/prediction.md).
