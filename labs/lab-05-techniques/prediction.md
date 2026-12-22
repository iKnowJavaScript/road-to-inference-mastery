# Lab 05 — predictions

**Fill this in and commit it BEFORE renting the GPU.** Once it's committed you can't move the
goalposts. Every delta is measured against the `baseline` config in `run-ab.sh`.

Date: 22/12/2026 · Model: `Qwen/Qwen3-8B` · GPU: H100 SXM 80GB · baseline precision: bf16 · context: 4096
· concurrency: 32 · price used: $4.40/hr 

---

## The baseline to bet against (Lab 04, c32)

| | Lab 04 measured |
|---|---|
| TTFT p50 | 132 ms |
| perceived TPS p50 | 136 tok/s/user |
| total TPS | 3,627 tok/s |
| $/M tokens | $0.323 |

---

## 1 · Per technique

Book's numbers to beat: FP8 **30–50%**, not 2× · prefix caching: big TTFT win, **zero** ITL change ·
n-gram on code: ITL win, **zero** TTFT change · n-gram on prose: ≈ nothing.

| Config | TTFT p50 change | perceived TPS change | total TPS change | Quality change | My reasoning |
|---|---|---|---|---|---|
| `fp8` | −20% | +30% | +40% | 0% | Weight quantization carries little risk to model precision, which is what's applied here. I expect better performance and not much degradation in quality. TTFT improves less than TPS: with a ~35-token prompt, most of TTFT at 32 users is waiting for a slot in the next step, not maths. |
| `prefix_cache` | −5% | 0% | 0% | 0% (lossless) | Prefix caching only skips prefill, so decode speed (TPS) doesn't change. The prompt is only ~35 tokens, so there's very little prefill to skip: high hit rate, small TTFT gain. No drop in output quality. |
| `ngram_code` | 0% | +30% | +30% | 0% (lossless) | No change in TTFT, but good gains in TPS, because the output repeats the input (code editing, autocomplete). Assumes Qwen3's thinking is off; with thinking on, the first 200 tokens are prose and the gain is ≈ 0. |
| `ngram_prose` | 0% | −5% | −5% | 0% (lossless) | Prose rarely repeats the prompt word for word, so most drafted tokens get rejected. The drafting and checking still cost a little, so it should be slightly slower than baseline. |
| `chunked_prefill` | +200% (~400 ms) | −25% | −25% | 0% (lossless) | Not a fair A/B: this config also switches to the ~2,900-token `long.txt` prompt, and vLLM V1 already chunks prefill by default. So the change is the long prompt, not chunking: each request has ~12× more prefill, and every decode step reads a bigger KV cache. |

## 2 · Prefix caching

| | Prediction |
|---|---|
| prefix cache hit rate | 85% |

*Reasoning: every request sends the same ~35-token prompt (chat template included). vLLM caches
whole 16-token blocks and always recomputes the last token, so ~32 of ~35 tokens hit. Because the
prompt is so short, the prefill saved is tiny. Expect a high hit rate but a small TTFT change.*

## 3 · The KV wall (`kv_wall`: `--max-num-seqs 256`, long prompt, 600 output tokens)

Each sequence is ~2,900 prompt + 600 output ≈ 3,500 tokens. vLLM said 397,312 tokens of KV cache,
so 397,312 ÷ 3,500 ≈ **113 sequences** fit.

| | Prediction |
|---|---|
| `running` will plateau at about | 32 at the script's default `CONC=32` · ~113 if swept to 128+ |
| peak KV cache usage | ~28% at c32 · ~95–100% if swept (then preemption) |
| `waiting` starts climbing at concurrency | never at c32 · ~113 if swept |

## 4 · Cost

| | Prediction |
|---|---|
| hourly rate I'll actually pay | $4.40/hr |
| GPU hours for the session | 2.5 h (script says 1–1.5 h for the 7 configs; Lab 04 took 3.13 h with setup and mistakes) |
| total spend | $11.00 |
| $/M tokens, baseline | $0.34 ($4.40 ÷ (3,627 tok/s × 3,600 s)) |
| $/M tokens, best config | $0.24 (config: fp8, +40% total TPS) |

---

## Afterwards

| | Predicted | Measured | Off by | Why |
|---|---|---|---|---|
| fp8 total TPS change | +40% | | | |
| prefix_cache TTFT change | −5% | | | |
| prefix_cache perceived TPS change | 0% | | | |
| ngram_code perceived TPS change | +30% | | | |
| ngram_prose perceived TPS change | −5% | | | |
| chunked_prefill TTFT change | +200% | | | |
| prefix hit rate | 85% | | | |
| kv_wall `running` plateau | 32 (c32) | | | |
| kv_wall peak KV | ~28% (c32) | | | |
| $/M tokens, best config | $0.24 (fp8) | | | |
