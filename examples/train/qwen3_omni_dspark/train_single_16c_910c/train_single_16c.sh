#!/bin/bash
# Single-node 16-card (Ascend 910C) DSpark training on Qwen3-Omni.
#
# Adapted from train_parallel/train_parallel.sh. Everything runs on ONE node:
# there are no platform env vars and no cross-node barriers. Every phase is
# idempotent -- re-running skips whatever is already done.
#
# Card layout (16 cards, 4 cards per vLLM server):
#   phase 1  convert   CPU only
#   phase 2  regen     4 plain TP4 servers (cards 0-3 / 4-7 / 8-11 / 12-15);
#                      one regen process per server, rows idx % NUM_SHARDS == i
#   phase 3  render    the same 4 servers render their own shard into
#                      prepared_shard{N}/, then the shards are merged + verified
#   phase 4  training   cards 0-3   hidden-states extraction server (TP4)
#                       cards 4-15  torchrun DDP (12 ranks)
#
# Why TP4 and not TP8: the thinker's audio encoder has 20 attention heads, and
# the tensor-parallel size must divide it. 4 divides 20; 8 and 16 do not.
#
# Every server and every regen/render job writes its own log under
# $WORK_DIR/logs/ so parallel output does not interleave.
#
# Paths: edit cluster_env.sh next to this script (or export the variables).
#
# Usage (from any directory that has no speculators/ checkout in it):
#   bash train_single_16c.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
LAUNCH_VLLM="$REPO_ROOT/scripts/launch_vllm.py"
PREPARE_PY="$SCRIPT_DIR/qwen3_omni_asr_prepare_data.py"
MERGE_PY="$SCRIPT_DIR/merge_prepared.py"
for f in "$LAUNCH_VLLM" "$PREPARE_PY" "$MERGE_PY"; do
    [[ -f "$f" ]] || { echo "ERROR: $f not found"; exit 1; }
done

if [[ -d "./speculators" && ! -f "./speculators/__init__.py" ]]; then
    echo "ERROR: launch from a directory without a 'speculators/' subdir" >&2
    exit 1
fi

# ===== Paths (defaults live in cluster_env.sh) =====
ENV_FILE="$SCRIPT_DIR/cluster_env.sh"
[[ -f "$ENV_FILE" ]] && source "$ENV_FILE"
CONV_DATA="$WORK_DIR/asr_conversations.jsonl"
PREPARED="$WORK_DIR/prepared"
HIDDEN_STATES="$WORK_DIR/hidden_states"
LOG_DIR="$WORK_DIR/logs"
MAX_SAMPLES="${MAX_SAMPLES:-0}"

# ===== Card layout =====
NUM_CARDS="${NUM_CARDS:-16}"
NUM_SHARDS="${NUM_SHARDS:-4}"        # parallel regen/render servers
SHARD_TP="${SHARD_TP:-4}"            # cards per server; keep at 4 (see header)
BASE_PORT="${BASE_PORT:-8000}"       # shard i listens on BASE_PORT + i
SERVER_START_TIMEOUT="${SERVER_START_TIMEOUT:-3600}"   # max wait for /health
SERVER_STAGGER="${SERVER_STAGGER:-10}"                 # seconds between server starts
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"

csv_range() {  # csv_range <first> <last>  ->  "first,first+1,...,last"
    local i out="$1"
    for ((i = $1 + 1; i <= $2; i++)); do out="$out,$i"; done
    echo "$out"
}

# Phase 4: extraction server cards vs. training cards must not overlap.
SERVER_GPUS="${SERVER_GPUS:-$(csv_range 0 $((SHARD_TP - 1)))}"
TRAIN_GPUS="${TRAIN_GPUS:-$(csv_range "$SHARD_TP" $((NUM_CARDS - 1)))}"
NUM_TRAIN_GPUS="${NUM_TRAIN_GPUS:-$(awk -F, '{print NF}' <<< "$TRAIN_GPUS")}"
VLLM_TP="${VLLM_TP:-$SHARD_TP}"
PORT="${PORT:-$BASE_PORT}"

# ===== Serving / training hyperparameters =====
CG_MODE="${CG_MODE:-FULL_DECODE_ONLY}"
MAX_SEQS="${MAX_SEQS:-64}"
CG_MAX_SIZE="${CG_MAX_SIZE:-32}"
MAX_SEQ="${MAX_SEQ:-4096}"
EPOCHS="${EPOCHS:-3}"
LR="${LR:-3e-4}"
NUM_LAYERS="${NUM_LAYERS:-5}"
REGEN_CONCURRENCY="${REGEN_CONCURRENCY:-64}"   # per shard (per server)
RENDER_NUM_PROC="${RENDER_NUM_PROC:-8}"        # per shard; x NUM_SHARDS in total

# DSpark parameters. BLOCK_SIZE is tied to the vLLM serving contract
# (num_speculative_tokens must equal it at serve time); the rest are
# training-side tunables.
BLOCK_SIZE="${BLOCK_SIZE:-7}"
TARGET_LAYER_IDS="${TARGET_LAYER_IDS:-1 12 23 34 45}"       # wide depth coverage
DRAFT_VOCAB_SIZE="${DRAFT_VOCAB_SIZE:-152064}"   # full vocab: no Chinese token exclusion
MARKOV_RANK="${MARKOV_RANK:-256}"                 # kimi reference; stronger intra-block deps
MASK_TOKEN_ID="${MASK_TOKEN_ID:-151676}"           # 151669 collides with <|audio_start|>
MAX_ANCHORS="${MAX_ANCHORS:-256}"                  # ASR short responses; was 3072 (waste)
LOSS_FN="${LOSS_FN:-{\"ce\": 0.1, \"tv\": 0.9}}"
# ========================================

# ===== Pre-flight checks =====
count_list() { awk -F, '{print NF}' <<< "$1"; }

[[ -n "$WORK_DIR" && "$WORK_DIR" != "/" ]] || { echo "ERROR: WORK_DIR is empty"; exit 1; }
mkdir -p "$WORK_DIR" "$LOG_DIR"
[[ -e "$MODEL" ]] || { echo "ERROR: MODEL=$MODEL not found (edit cluster_env.sh)"; exit 1; }
(( NUM_SHARDS * SHARD_TP <= NUM_CARDS )) || {
    echo "ERROR: NUM_SHARDS($NUM_SHARDS) x SHARD_TP($SHARD_TP) exceeds NUM_CARDS($NUM_CARDS)"; exit 1; }
(( VLLM_TP == $(count_list "$SERVER_GPUS") )) || {
    echo "ERROR: VLLM_TP($VLLM_TP) must equal the number of SERVER_GPUS($SERVER_GPUS)"; exit 1; }
(( NUM_TRAIN_GPUS == $(count_list "$TRAIN_GPUS") && NUM_TRAIN_GPUS > 0 )) || {
    echo "ERROR: NUM_TRAIN_GPUS($NUM_TRAIN_GPUS) must equal the number of TRAIN_GPUS($TRAIN_GPUS)"; exit 1; }

# A finished shard records the shard count it was produced with. Mixing
# shards from runs with different NUM_SHARDS would double-count rows.
for meta in "$WORK_DIR"/prepared_shard*/.shard_meta; do
    [[ -f "$meta" ]] || continue
    recorded="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["shard_count"])' "$meta")"
    [[ "$recorded" == "$NUM_SHARDS" ]] || {
        echo "ERROR: $meta was produced with shard_count=$recorded, but NUM_SHARDS=$NUM_SHARDS." >&2
        echo "       Keep NUM_SHARDS=$recorded, or use a fresh WORK_DIR." >&2
        exit 1
    }
done

LIMIT_ARGS=()
if [[ "$MAX_SAMPLES" -gt 0 ]]; then
    LIMIT_ARGS=(--limit "$MAX_SAMPLES")
fi

echo "single node: $NUM_CARDS cards, $NUM_SHARDS regen/render servers x TP$SHARD_TP"
echo "  extraction server: cards $SERVER_GPUS (TP$VLLM_TP)   training: cards $TRAIN_GPUS ($NUM_TRAIN_GPUS ranks)"
echo "  work_dir=$WORK_DIR  max_samples=$MAX_SAMPLES"

# ===== Helpers =====
SERVER_PIDS=()          # vLLM servers started by this script
SHARD_SERVER_PID=()     # server pid per shard index
SHARD_PORTS=()          # port per shard index
JOB_PIDS=()             # parallel regen/render jobs currently running
JOB_SHARDS=()           # shard index of each entry in JOB_PIDS
JOB_OK=()
JOB_FAILED=()

stop_pid() {  # stop_pid <pid>
    local pid="$1" waited=0
    kill "$pid" 2>/dev/null || true
    while kill -0 "$pid" 2>/dev/null && (( waited < 60 )); do
        sleep 1; waited=$((waited + 1))
    done
    kill -0 "$pid" 2>/dev/null && kill -9 "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
}

cleanup() {
    local pid
    for pid in ${JOB_PIDS[@]+"${JOB_PIDS[@]}"} ${SERVER_PIDS[@]+"${SERVER_PIDS[@]}"}; do
        stop_pid "$pid"
    done
}
trap cleanup EXIT

wait_health() {  # wait_health <pid> <port> <label> <log>
    local waited=0
    until curl -sf "http://localhost:$2/health" > /dev/null 2>&1; do
        if ! kill -0 "$1" 2>/dev/null; then
            echo "ERROR: $3 exited before becoming healthy, see $4" >&2
            exit 1
        fi
        sleep 5; waited=$((waited + 5))
        if (( waited % 60 == 0 )); then echo "  waiting for $3 (${waited}s)"; fi
        if (( waited >= SERVER_START_TIMEOUT )); then
            echo "ERROR: timed out waiting for $3, see $4" >&2
            exit 1
        fi
    done
    echo "=== $3 healthy on :$2 ==="
}

start_shard_server() {  # start_shard_server <shard>
    local i="$1" gpus port log
    gpus="$(csv_range $((i * SHARD_TP)) $(((i + 1) * SHARD_TP - 1)))"
    port=$((BASE_PORT + i))
    log="$LOG_DIR/server.shard${i}.log"
    echo "=== [shard $i] starting plain server: cards $gpus, TP$SHARD_TP, port $port (log: $log) ==="
    ASCEND_RT_VISIBLE_DEVICES="$gpus" \
        vllm serve "$MODEL" \
        --port "$port" --tensor-parallel-size "$SHARD_TP" \
        --allowed-local-media-path "$AUDIO_ROOT" \
        --enable-scale-out \
        --max-model-len 8192 --gpu-memory-utilization "$GPU_MEM_UTIL" \
        --compilation-config "{\"cudagraph_mode\": \"$CG_MODE\"}" \
        --max-num-seqs "$MAX_SEQS" --max-cudagraph-capture-size "$CG_MAX_SIZE" \
        > "$log" 2>&1 &
    SERVER_PIDS+=($!)
    disown "$!" 2>/dev/null || true   # no "Terminated" notices when stopped
    SHARD_SERVER_PID[$i]=$!
    SHARD_PORTS[$i]="$port"
}

stop_servers() {
    local pid
    for pid in "${SERVER_PIDS[@]+"${SERVER_PIDS[@]}"}"; do
        stop_pid "$pid"
    done
    SERVER_PIDS=()
    echo "=== plain servers stopped ==="
}

# Waits for every running JOB_PIDS entry. Fills JOB_OK / JOB_FAILED with the
# shard indices; returns nonzero if any job failed.
wait_jobs() {
    local idx
    JOB_OK=()
    JOB_FAILED=()
    (( ${#JOB_PIDS[@]} > 0 )) || return 0
    for idx in "${!JOB_PIDS[@]}"; do
        if wait "${JOB_PIDS[$idx]}"; then
            JOB_OK+=("${JOB_SHARDS[$idx]}")
        else
            JOB_FAILED+=("${JOB_SHARDS[$idx]}")
        fi
    done
    JOB_PIDS=()
    JOB_SHARDS=()
    (( ${#JOB_FAILED[@]} == 0 ))
}

# finish_jobs <phase> <job-name> <done-flag-prefix> <write-shard-meta: 0|1>
# Marks the shards whose jobs succeeded; exits if any job failed (the failed
# shards get no flag, so a re-run redoes only them). Logs are
# $LOG_DIR/<job-name>.shard<N>.log.
finish_jobs() {
    local i
    for i in "${JOB_OK[@]+"${JOB_OK[@]}"}"; do
        if [[ "$4" == 1 ]]; then
            printf '{"shard_index": %d, "shard_count": %d}\n' "$i" "$NUM_SHARDS" \
                > "$WORK_DIR/prepared_shard${i}/.shard_meta"
        fi
        touch "$WORK_DIR/.$3_$i"
    done
    if (( ${#JOB_FAILED[@]} > 0 )); then
        echo "ERROR: $1 ($2) failed for shard(s): ${JOB_FAILED[*]} -- see $LOG_DIR/$2.shard*.log" >&2
        echo "       Fix the cause and re-run this script; finished shards are skipped." >&2
        exit 1
    fi
    echo "=== $1 ($2) done for shard(s): ${JOB_OK[*]} ==="
}

# ================= Phase 1: convert (CPU only) =================
if [[ ! -s "$CONV_DATA" ]]; then
    echo "=== phase 1: convert ==="
    python3 "$PREPARE_PY" convert --input "$RAW_DATA" --output "$CONV_DATA" \
        ${LIMIT_ARGS[@]+"${LIMIT_ARGS[@]}"}
else
    echo "=== phase 1 skipped: conversations exist ==="
fi

# ================= Phases 2 + 3: which shards still need work? =================
# Guard: a flag without its artifact means the data was cleaned up or the run
# was interrupted -- drop it so that shard is redone.
regen_pending() {  # regen_pending <shard>
    local flag="$WORK_DIR/.regen_done_$1" shard="$WORK_DIR/asr_onpolicy.shard$1.jsonl"
    if [[ -f "$flag" && ! -s "$shard" ]]; then
        echo "=== [shard $1] stale regen flag (no $shard); re-running regen ==="
        rm -f "$flag"
    fi
    [[ ! -f "$flag" ]]
}

render_pending() {  # render_pending <shard>
    local flag="$WORK_DIR/.render_done_$1" dir="$WORK_DIR/prepared_shard$1"
    if [[ -f "$flag" && ! -f "$dir/.shard_meta" ]]; then
        echo "=== [shard $1] stale render flag (no $dir/.shard_meta); re-running render ==="
        rm -f "$flag"
    fi
    if [[ ! -f "$flag" && -d "$dir" ]]; then
        # Interrupted render: prepare-data would skip these half-written
        # arrow files instead of rebuilding them.
        echo "=== [shard $1] removing incomplete $dir ==="
        rm -rf "$dir"
    fi
    [[ ! -f "$flag" ]]
}

TODO_REGEN=()
TODO_RENDER=()
NEED_SERVER=()
for i in $(seq 0 $((NUM_SHARDS - 1))); do
    regen_needed=0
    render_needed=0
    regen_pending "$i" && regen_needed=1
    render_pending "$i" && render_needed=1
    (( regen_needed )) && TODO_REGEN+=("$i")
    (( render_needed )) && TODO_RENDER+=("$i")
    if (( regen_needed || render_needed )); then
        NEED_SERVER+=("$i")
    else
        echo "=== [shard $i] regen + render already done ==="
    fi
done

if (( ${#NEED_SERVER[@]} > 0 )); then
    # Stagger the starts a little so the servers do not all read the
    # weights from disk at the same instant.
    started=0
    for i in "${NEED_SERVER[@]}"; do
        (( started > 0 )) && sleep "$SERVER_STAGGER"
        start_shard_server "$i"
        started=$((started + 1))
    done
    for i in "${NEED_SERVER[@]}"; do
        wait_health "${SHARD_SERVER_PID[$i]}" "${SHARD_PORTS[$i]}" "shard $i server" "$LOG_DIR/server.shard${i}.log"
    done
fi

# ================= Phase 2: parallel regen =================
if (( ${#TODO_REGEN[@]} > 0 )); then
    for i in "${TODO_REGEN[@]}"; do
        echo "=== [shard $i] phase 2: regen $i/$NUM_SHARDS (log: $LOG_DIR/regen.shard${i}.log) ==="
        python3 "$PREPARE_PY" regen \
            --input "$CONV_DATA" --output "$WORK_DIR/asr_onpolicy.shard${i}.jsonl" \
            --endpoint "http://localhost:${SHARD_PORTS[$i]}/v1" \
            --temperature 0.0 --max-tokens 2048 \
            --concurrency "$REGEN_CONCURRENCY" --resume \
            --shard-index "$i" --shard-count "$NUM_SHARDS" \
            ${LIMIT_ARGS[@]+"${LIMIT_ARGS[@]}"} \
            > "$LOG_DIR/regen.shard${i}.log" 2>&1 &
        JOB_PIDS+=($!)
        JOB_SHARDS+=("$i")
    done
    wait_jobs || true
    finish_jobs "phase 2" "regen" "regen_done" 0
else
    echo "=== phase 2 skipped: all regen flags exist ==="
fi

# ================= Phase 3: parallel render + merge =================
if (( ${#TODO_RENDER[@]} > 0 )); then
    for i in "${TODO_RENDER[@]}"; do
        echo "=== [shard $i] phase 3: rendering (log: $LOG_DIR/render.shard${i}.log) ==="
        speculators prepare-data \
            --model "$MODEL" --data "$WORK_DIR/asr_onpolicy.shard${i}.jsonl" \
            --output "$WORK_DIR/prepared_shard${i}" \
            --seq-length "$MAX_SEQ" \
            --render-endpoint "http://localhost:${SHARD_PORTS[$i]}" \
            --num-preprocessing-workers "$RENDER_NUM_PROC" \
            > "$LOG_DIR/render.shard${i}.log" 2>&1 &
        JOB_PIDS+=($!)
        JOB_SHARDS+=("$i")
    done
    wait_jobs || true
    finish_jobs "phase 3" "render" "render_done" 1
else
    echo "=== phase 3 render skipped: all render flags exist ==="
fi

stop_servers

echo "=== phase 3: merging $NUM_SHARDS shards ==="
python3 "$MERGE_PY" --work-dir "$WORK_DIR" --shard-count "$NUM_SHARDS"
touch "$WORK_DIR/.data_ready"
echo "=== all data ready: $PREPARED ==="

# ================= Phase 4: extraction server + training =================
echo "=== phase 4: extraction server + training ==="
EXTRACT_LOG="$LOG_DIR/server.extract.log"
echo "extraction server log: $EXTRACT_LOG"
ASCEND_RT_VISIBLE_DEVICES="$SERVER_GPUS" \
    python "$LAUNCH_VLLM" "$MODEL" \
    --target-layer-ids $TARGET_LAYER_IDS \
    --hidden-states-path "$HIDDEN_STATES" \
    --provenance-dir "$WORK_DIR/checkpoints" \
    -- --port "$PORT" --tensor-parallel-size "$VLLM_TP" \
       --allowed-local-media-path "$AUDIO_ROOT" \
       --max-model-len 8192 --gpu-memory-utilization "$GPU_MEM_UTIL" \
       --compilation-config "{\"cudagraph_mode\": \"$CG_MODE\"}" \
       --max-num-seqs "$MAX_SEQS" --max-cudagraph-capture-size "$CG_MAX_SIZE" \
       > "$EXTRACT_LOG" 2>&1 &
EXTRACT_PID=$!
SERVER_PIDS+=("$EXTRACT_PID")
disown "$EXTRACT_PID" 2>/dev/null || true
wait_health "$EXTRACT_PID" "$PORT" "extraction server" "$EXTRACT_LOG"

ASCEND_RT_VISIBLE_DEVICES="$TRAIN_GPUS" \
    torchrun --standalone --nproc_per_node "$NUM_TRAIN_GPUS" \
    -m speculators.train \
    --verifier-name-or-path "$MODEL" \
    --data-path "$PREPARED" \
    --vllm-endpoint "http://localhost:${PORT}/v1" \
    --save-path "$WORK_DIR/checkpoints" \
    --speculator-type dspark --draft-arch qwen3 \
    --draft-vocab-size "$DRAFT_VOCAB_SIZE" \
    --block-size "$BLOCK_SIZE" --num-layers "$NUM_LAYERS" \
    --target-layer-ids $TARGET_LAYER_IDS \
    --full-attention-indices $(seq 0 $((NUM_LAYERS - 1))) \
    --markov-rank "$MARKOV_RANK" --markov-head-type vanilla \
    --enable-confidence-head --confidence-head-with-markov \
    --mask-token-id "$MASK_TOKEN_ID" \
    --draft-attn-impl sdpa \
    --max-anchors "$MAX_ANCHORS" --total-seq-len "$MAX_SEQ" \
    --epochs "$EPOCHS" --lr "$LR" \
    --loss-fn "$LOSS_FN" \
    --on-missing generate

stop_servers
echo "done. Checkpoints: $WORK_DIR/checkpoints  (extraction server log: $EXTRACT_LOG)"
