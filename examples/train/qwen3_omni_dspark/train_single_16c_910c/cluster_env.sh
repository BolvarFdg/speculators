# Path configuration for the single-node 16-card pipeline.
#
# This is the ONLY file you need to edit for paths. Every value is a default:
# exporting the same variable before launching overrides it, e.g.
#   WORK_DIR=/data/dspark bash train_single_16c.sh

# Verifier (Qwen3-Omni-30B-A3B) checkpoint directory
MODEL="${MODEL:-/path/to/Qwen3-Omni-30B-A3B-Instruct}"

# All pipeline artifacts live under this tree:
# asr_conversations.jsonl, asr_onpolicy.shard*.jsonl, prepared_shard*/,
# prepared/, hidden_states/, checkpoints/, logs/
WORK_DIR="${WORK_DIR:-/path/to/dspark}"

# Directory covering all audio files
AUDIO_ROOT="${AUDIO_ROOT:-/path/to/audios}"

# Raw ASR jsonl (messages/audios/ground_truth rows)
RAW_DATA="${RAW_DATA:-/path/to/all_asr.jsonl}"
