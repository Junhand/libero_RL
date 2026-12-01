#!/usr/bin/env bash
# Baseline evaluation and rollout collection, shared by RECAP / STEAM / RL Token.
# Usage: bash scripts/repro/1_data.sh [all|baseline|collect|convert]
# env: ROUNDS (12)         number of train collection rounds (about 360-400 episodes and 1.5-2 h each)
#      EPOCHS (150)        rollout epochs per train round (2 parallel envs)
#      ADV_ROUNDS (4)      the first N rounds form the subset that gets advantage labels (about 1,460 episodes)
set -euo pipefail
source "$(dirname "$0")/env.sh"
ROUNDS=${ROUNDS:-12}; EPOCHS=${EPOCHS:-150}; ADV_ROUNDS=${ADV_ROUNDS:-4}
RAW="$ROOT/collected_v2/repro"; PARTS="$DATA/rounds"
[ "$ADV_ROUNDS" -le "$ROUNDS" ] || die "ADV_ROUNDS ($ADV_ROUNDS) must be <= ROUNDS ($ROUNDS)"

baseline() { need "$SMOLVLA"; eval_vla base; }

# collect_one <name> <env seed> <noise seed> <rollout epochs>
collect_one() {
  local name=$1 seed=$2 noise=$3 epochs=$4 dir="$RAW/$1" log="$LOGDIR/collect_$1.log"
  [ -f "$dir/.done" ] && { say "collect $name: already done"; return; }
  [ -e "$dir" ] && die "$dir exists without .done (a crashed run). Move it away, then run again."
  say "collect $name  (log: $log)"
  ( activate "$VENV_VLA"; cd "$RLINF"
    bash evaluations/run_eval.sh libero libero_10_smolvla_collect \
      rollout.model.model_path="$SMOLVLA" rollout.model.smolvla.vlm_model_name="$VLM" \
      rollout.model.smolvla.noise_seed="$noise" env.eval.seed="$seed" \
      env.eval.data_collection.save_dir="$dir" env.eval.rollout_epoch="$epochs" env.eval.total_num_envs=2 \
      env.eval.ignore_terminations=False env.eval.data_collection.fps=10 ) > "$log" 2>&1
  touch "$dir/.done"
}

collect() {
  need "$SMOLVLA"
  collect_one eval 200000 700000 "${EVAL_EPOCHS:-30}"
  local r
  for r in $(seq 1 "$ROUNDS"); do
    collect_one "train_r$r" $((100000 + 100 * r)) $((600000 + 100 * r)) "$EPOCHS"
  done
}

# convert_one <raw dir> <dst dataset> [extra args]: RLinf LeRobot v3.0 shards -> one LeRobot v2.1 dataset
convert_one() {
  local src=$1 dst=$2; shift 2
  [ -d "$dst" ] && { say "convert $(basename "$dst"): already done"; return; }
  need "$src/.done"
  ( cd "$ROOT"; pixi run -e lerobot-v21 python scripts/convert_rlinf_collected_to_v21.py \
      --src "$src" --dst "$dst" --workers "${WORKERS:-4}" "$@" )
}
merge() {
  local dst=$1; shift
  [ -d "$dst" ] && { say "merge $(basename "$dst"): already done"; return; }
  ( cd "$ROOT"; pixi run -e lerobot-v21 python scripts/merge_v21_datasets.py --dst "$dst" "$@" )
}

convert() {
  mkdir -p "$PARTS"
  convert_one "$RAW/eval" "$EVAL" --max-episodes 64
  local r all=() adv=()
  for r in $(seq 1 "$ROUNDS"); do
    convert_one "$RAW/train_r$r" "$PARTS/train_r$r"
    all+=("$PARTS/train_r$r"); [ "$r" -le "$ADV_ROUNDS" ] && adv+=("$PARTS/train_r$r")
  done
  merge "$TRAIN" "${all[@]}"
  merge "$TRAIN_ADV" "${adv[@]}"
}

case "${1:-all}" in
  baseline) baseline ;; collect) collect ;; convert) convert ;;
  all) baseline; collect; convert ;;
  *) die "unknown step: $1" ;;
esac
say "data step done: ${1:-all}"
