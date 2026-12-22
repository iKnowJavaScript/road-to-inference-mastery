#!/usr/bin/env bash
# Lab 05 — unattended A/B sweep.
#
# Launches vLLM once per configuration, waits for it to be ready, runs the
# Lab 01 harness against it, saves the JSON, tears the server down, repeats.
# Then prints a comparison table.
#
#   ./run-ab.sh                 # all configs
#   ./run-ab.sh fp8 ngram_code  # just these
#
# WHY A SCRIPT: you are paying by the hour. Your thinking time is the most
# expensive thing on the clock. Start this, walk away, come back to a table.
#
# Expected: ~8-12 min per config (restart ~15s once weights are cached, plus
# the bench run). All nine configs is roughly 1.3-1.8 GPU-hours.

set -uo pipefail

MODEL="${MODEL:-Qwen/Qwen3-8B}"
PORT="${PORT:-8000}"
HOST=127.0.0.1                      # NEVER localhost: Node resolves ::1, vLLM binds IPv4
BENCH="../lab-01-latency-truth/bench.mjs"
OUTDIR="${OUTDIR:-../../benchmarks}"
LOGDIR="${LOGDIR:-./logs}"
N="${N:-400}"
CONC="${CONC:-32}"
MAXTOK="${MAXTOK:-200}"

mkdir -p "$LOGDIR" "$OUTDIR"

# ---------------------------------------------------------------------------
# CONFIGURATIONS
#
# name | extra vllm serve flags | bench extra flags
#
# Flag names drift between vLLM versions. Check `vllm serve --help` for yours
# BEFORE a paid session and fix anything that errors — a failed launch still
# costs you the GPU-minutes.
# ---------------------------------------------------------------------------
COMMON="--max-model-len 4096 --max-num-seqs 64 --gpu-memory-utilization 0.90"

# Every run turns Qwen3's thinking OFF, so the output is the answer itself. With thinking on,
# the first 200 tokens are "Okay, the user wants..." prose, which hides what n-gram speculation
# does on code. vLLM ignores the OpenAI-style `reasoning` field; this is the knob it reads.
BENCH_COMMON='--extra-body {"chat_template_kwargs":{"enable_thinking":false}}'

# Each technique is compared against a control with the SAME prompt (see compare.mjs):
#   baseline       -> fp8, prefix_cache, ngram_prose   (default short prompt)
#   code_baseline  -> ngram_code                       (prompts/code.txt)
#   long_baseline  -> chunked_prefill                  (prompts/long.txt)
#   kv_wall has no control: it is read from the server metrics, not from deltas.
declare -A CONFIGS=(
  # the control: prefix caching explicitly OFF so the comparison is honest
  [baseline]="--no-enable-prefix-caching|"
  # 5.1 — the only lossy technique. Book predicts 30-50%, not 2x.
  [fp8]="--quantization fp8 --no-enable-prefix-caching|"
  # 5.3.1 — the Ch 4 debt. Same prompt every request, so expect a high hit rate.
  [prefix_cache]="--enable-prefix-caching|"
  # control for ngram_code: same code prompt, no speculation
  [code_baseline]="--no-enable-prefix-caching|--prompt-file prompts/code.txt"
  # 5.2.4 — n-gram needs output to resemble input, so this gets a CODE prompt.
  [ngram_code]="--no-enable-prefix-caching --speculative-config {\"method\":\"ngram\",\"num_speculative_tokens\":5,\"prompt_lookup_max\":4}|--prompt-file prompts/code.txt"
  # the same speculation on generic prose, to prove the domain dependence
  [ngram_prose]="--no-enable-prefix-caching --speculative-config {\"method\":\"ngram\",\"num_speculative_tokens\":5,\"prompt_lookup_max\":4}|"
  # control for chunked_prefill: long prompt, vLLM's default chunk budget (bigger than the prompt)
  [long_baseline]="--no-enable-prefix-caching|--prompt-file prompts/long.txt"
  # 5.3.4 — vLLM V1 always chunks; the knob is the chunk size. 2048 splits each ~2,900-token
  # prompt across two steps, so decode for everyone else keeps moving in between.
  [chunked_prefill]="--no-enable-prefix-caching --max-num-batched-tokens 2048|--prompt-file prompts/long.txt"
  # the KV wall you never hit in Lab 04: raise the cap, make requests long, AND send enough of
  # them. ~113 sequences of ~3,500 tokens fit; 128 users pushes past that.
  [kv_wall]="--max-num-seqs 256 --no-enable-prefix-caching|--prompt-file prompts/long.txt --max-tokens 600 -c 128"
)

ORDER=(baseline fp8 prefix_cache ngram_prose code_baseline ngram_code long_baseline chunked_prefill kv_wall)
[ $# -gt 0 ] && ORDER=("$@")

# ---------------------------------------------------------------------------

stop_server() {
  pkill -f "vllm serve" 2>/dev/null
  for _ in $(seq 1 30); do
    pgrep -f "vllm serve" >/dev/null || return 0
    sleep 1
  done
  pkill -9 -f "vllm serve" 2>/dev/null
  sleep 2
}

wait_ready() {                       # $1 = log file, $2 = timeout seconds
  for i in $(seq 1 "$2"); do
    if curl -sf "http://$HOST:$PORT/health" >/dev/null 2>&1; then
      echo "  ready after ${i}s"
      return 0
    fi
    if ! pgrep -f "vllm serve" >/dev/null; then
      echo "  !! server died. last 25 log lines:"
      tail -25 "$1" | sed 's/^/     /'
      return 1
    fi
    sleep 1
  done
  echo "  !! timed out after $2s"
  tail -25 "$1" | sed 's/^/     /'
  return 1
}

trap 'echo; echo "interrupted — stopping server"; stop_server; exit 130' INT TERM

echo "=============================================================="
echo " Lab 05 A/B  ·  $MODEL  ·  n=$N c=$CONC max_tokens=$MAXTOK"
echo " configs: ${ORDER[*]}"
echo "=============================================================="

FAILED=()
for name in "${ORDER[@]}"; do
  spec="${CONFIGS[$name]:-}"
  if [ -z "$spec" ]; then echo "unknown config: $name"; continue; fi
  serve_flags="${spec%%|*}"
  bench_flags="${spec##*|}"
  log="$LOGDIR/$name.log"

  echo
  echo "──────────────────────────────────────────────────────────────"
  echo " $name"
  echo "   serve: $serve_flags"
  echo "   bench: ${bench_flags:-<defaults>}"
  stop_server

  # shellcheck disable=SC2086
  nohup vllm serve "$MODEL" $COMMON $serve_flags --host "$HOST" --port "$PORT" \
        > "$log" 2>&1 &

  if ! wait_ready "$log" 420; then FAILED+=("$name"); continue; fi

  # watch the server DURING the run: peaks of running / waiting / KV, which an end-of-run
  # snapshot can't show (everything is back to 0 by then)
  node ../lab-04-vllm/watch-metrics.mjs --url "http://$HOST:$PORT" \
       --out "$LOGDIR/$name.watch.json" > "$LOGDIR/$name.watch.txt" 2>&1 &
  watch_pid=$!

  # later flags win, so a config's own -c / --max-tokens override the defaults
  # shellcheck disable=SC2086
  node "$BENCH" --base-url "http://$HOST:$PORT/v1" --model "$MODEL" \
       -n "$N" -c "$CONC" --max-tokens "$MAXTOK" \
       --out-dir "$OUTDIR" --label "lab05-$name" $BENCH_COMMON $bench_flags \
    || FAILED+=("$name (bench)")

  kill -TERM "$watch_pid" 2>/dev/null; wait "$watch_pid" 2>/dev/null
  echo "  --- server peaks (full summary: $LOGDIR/$name.watch.txt) ---"
  grep -E 'peak (requests|KV)' "$LOGDIR/$name.watch.txt" | sed 's/^/     /'

  # server-side counters at the end of the run: cache hits, speculation, KV
  echo "  --- server counters ---"
  curl -s "http://$HOST:$PORT/metrics" \
    | grep -E '^vllm:(prefix_cache|spec_decode|kv_cache_usage|num_requests)' \
    | grep -v '_bucket' | sed 's/^/     /' | head -20
  curl -s "http://$HOST:$PORT/metrics" > "$LOGDIR/$name.metrics.txt"
done

stop_server
echo
echo "=============================================================="
[ ${#FAILED[@]} -gt 0 ] && echo " FAILED: ${FAILED[*]}"
echo " logs in $LOGDIR, results in $OUTDIR"
echo "=============================================================="
node compare.mjs lab05-
