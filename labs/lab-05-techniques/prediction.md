# Lab 05 — predictions

**Fill this in and commit it BEFORE renting the GPU.** Once it's committed you can't move the
goalposts. Each delta is measured against the control with the same prompt: `baseline` (short prompt),
`code_baseline` (for `ngram_code`) or `long_baseline` (for `chunked_prefill`). Qwen3's thinking is
off in every run.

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
| `ngram_code` | 0% | +30% | +30% | 0% (lossless) | No change in TTFT, but good gains in TPS, because the output repeats the input (code editing, autocomplete). Measured against `code_baseline` (same code prompt), with thinking off so the output is the code itself. |
| `ngram_prose` | 0% | −5% | −5% | 0% (lossless) | Prose rarely repeats the prompt word for word, so most drafted tokens get rejected. The drafting and checking still cost a little, so it should be slightly slower than baseline. |
| `chunked_prefill` | +20% | +5% | 0% | 0% (lossless) | Against `long_baseline` (same 3,161-token prompt). vLLM V1 always chunks; this run shrinks the chunk to 2,048 tokens, so each prompt takes two steps instead of one. Its own first token comes a bit later, but decode steps for everyone else carry less prefill, so per-user speed is a little steadier. Total throughput about the same. |

## 2 · Prefix caching

| | Prediction |
|---|---|
| prefix cache hit rate | 85% |

*Reasoning: every request sends the same ~35-token prompt (chat template included). vLLM caches
whole 16-token blocks and always recomputes the last token, so ~32 of ~35 tokens hit. Because the
prompt is so short, the prefill saved is tiny. Expect a high hit rate but a small TTFT change.*

## 3 · The KV wall (`kv_wall`: `--max-num-seqs 256`, long prompt, 600 output tokens)

Run at 128 users. Each sequence is 3,161 prompt + 600 output ≈ 3,761 tokens. vLLM said 397,312
tokens of KV cache, so 397,312 ÷ 3,761 ≈ **105 sequences** fit.

| | Prediction |
|---|---|
| `running` will plateau at about | 105 requests |
| peak KV cache usage | ~98% (then vLLM preempts) |
| peak `waiting` at 128 users | ~23 requests |

## 4 · Cost

| | Prediction |
|---|---|
| hourly rate I'll actually pay | $4.40/hr |
| GPU hours for the session | 2.75 h (script says 1.3–1.8 h for the 9 configs; Lab 04 took 3.13 h with setup and mistakes) |
| total spend | $12.10 |
| $/M tokens, baseline | $0.34 ($4.40 ÷ (3,627 tok/s × 3,600 s)) |
| $/M tokens, best config | $0.24 (config: fp8, +40% total TPS) |

---

## Afterwards

Measured 23 Dec 2026 on vLLM 0.35.0. Token counts corrected from the server's counter (chunks ≠ tokens).
TTFT deltas are inside run-to-run noise (an identical baseline rerun moved TTFT p50 by −34%).

| | Predicted | Measured | Off by | Why |
|---|---|---|---|---|
| fp8 total TPS change | +40% | +42% | ✓ | half the weight bytes per step; inside the book's 30–50% |
| fp8 perceived TPS change | +30% | +43% | +13 pts | decode is memory-bound, so per-user speed scales with bytes read |
| fp8 TTFT change | −20% | −19% | ✓ (but noise) | baseline rerun moved −34% on its own |
| prefix_cache TTFT change | −5% | −20% | noise | 0 cache hits, so this can't be caching |
| prefix_cache perceived TPS change | 0% | 0% | ✓ | caching skips prefill, not decode |
| ngram_code perceived TPS change | +30% | +61% | +31 pts | 20.7% of 5-token drafts accepted ≈ 2 tokens per step |
| ngram_prose perceived TPS change | −5% | −14% | 3× worse | 0.1% accepted; every step pays to verify 5 rejected tokens |
| chunked_prefill TTFT change | +20% | p50 +9%, p95 −27% | half | it helps the tail, as the book says |
| prefix hit rate | 85% | 0% | wrong | 64-token cache blocks; the prompt is 36 tokens |
| kv_wall `running` plateau | 105 | 128 | +22% | sequences were ~2,580 tokens, not 3,761, so all 128 fit |
| kv_wall peak KV | ~98% | 83.6% | wall not hit | prompts 2,410 tokens, answers stopped at ~172 of 600 |
| kv_wall peak `waiting` | ~23 | 113 | 5× | the burst of 128 prompts queueing for prefill, not KV pressure (0 preemptions) |
| $/M tokens, best config | $0.24 (fp8) | $0.209 (ngram_code) · $0.223 (fp8) | ✓ | |
