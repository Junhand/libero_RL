#!/usr/bin/env bash
# RL Token (RLT) on a frozen SmolVLA (reported best: success_once 0.74, "H").
# Usage: bash scripts/repro/4_rltoken.sh [all|features|token|actor_d|actor_g|actor_h|eval|eval_base]
#   features  cache the VLA image tokens of every frame          (about 100 GB)
#   token     Stage 1: train the RL token (6,000 steps, ~25 min)
#   actor_d   Stage 2: first-grasp actor, 250 epochs (UTD 1) + 250 epochs (UTD 5) = D, step 500
#   actor_g   continue D with the two-grasp gate to step 750 = G
#   actor_h   second-grasp actor from scratch, 400 epochs, G frozen for the first grasp = H
#   eval      H on the 50 fixed initial states        eval_base: SmolVLA alone through the same code path
# env: TRAIN_ENVS (3), EVAL_SEED (930000). 24 GB GPU, 25 GB host memory was enough.
set -euo pipefail
source "$(dirname "$0")/env.sh"
RLT="$OUT/rlt"; TOKEN="$RLT/stage1/rlt_stage1_ckpt.pt"; EVAL_SEED=${EVAL_SEED:-930000}

FEAT_ARGS() {   # frozen SmolVLA + RL token
  echo "rollout.rlt_feature_model.model_path=$SMOLVLA rollout.rlt_feature_model.smolvla.vlm_model_name=$VLM rollout.rlt_feature_model.smolvla.rlt_token_ckpt=$TOKEN"
}

features() {
  need "$SMOLVLA" "$TRAIN" "$EVAL" "$SFT"
  ( activate "$VENV_VLA"
    python "$ROOT/scripts/repro/rlt_extract.py" --rlinf "$RLINF" --model "$SMOLVLA" --vlm "$VLM" \
      --out "$RLT/stage1" --train "$TRAIN" --eval "$EVAL" --demo "$SFT" --task "$TASK" )
}

token() {
  need "$RLT/stage1/feats/train.done" "$RLT/stage1/feats_demo/sft_target3.done"
  ( activate "$VENV_VLA"
    ROOT="$ROOT" FEATS="$RLT/stage1/feats" STEPS=6000 python "$ROOT/scripts/rlt/stage1/train_stage1.py" ) \
    | tee "$LOGDIR/rlt_stage1.log"
}

# Newest complete checkpoint (weights + replay buffer) of an experiment, or empty.
latest() {
  local d
  for d in "$RLT/stage2/$1"/*/"$1"/checkpoints/global_step_*; do
    if [ -f "$d/actor/model_state_dict/full_weights.pt" ] && [ -f "$d/actor/sac_components/replay_buffer/rank_0/metadata.json" ]; then
      echo "${d##*_} $d"
    fi
  done | sort -n | tail -1 | cut -d' ' -f2-
}

COMMON_TRAIN="actor.micro_batch_size=128 actor.global_batch_size=512
  algorithm.rlt_schedule.warmup_min_size=1000 algorithm.replay_buffer.min_buffer_size=1000
  algorithm.rlt_phase_return=False runner.save_interval=50 env.eval.total_num_envs=2"
WARMUP="algorithm.rlt_schedule.warmup_post_collect_updates=1000
  algorithm.actor_weight_schedule.warmup_updates=1000 algorithm.actor_weight_schedule.ramp_updates=1000"
NO_WARMUP="algorithm.rlt_schedule.warmup_post_collect_updates=0
  algorithm.actor_weight_schedule.warmup_updates=0 algorithm.actor_weight_schedule.ramp_updates=0"
UTD5="algorithm.update_epoch=25 algorithm.rlt_schedule.max_updates_per_train_step=400"
GRASP1="env.train.rlt_policy_switch.mode=grasp_subtask env.train.max_episode_steps=200 env.train.max_steps_per_rollout_epoch=200"
GRASP2="env.train.rlt_policy_switch.mode=grasp_subtask env.train.rlt_policy_switch.num_phases=2
  env.train.max_episode_steps=400 env.train.max_steps_per_rollout_epoch=400 algorithm.rlt_segment_terminal=True"

# train_actor <name> <final step> <seed> <init checkpoint or ""> [overrides...]
# Re-running resumes from the newest checkpoint of <name> (weights + replay buffer, no warm-up again).
train_actor() {
  local name=$1 total=$2 seed=$3 init=$4; shift 4
  local ck resume=""
  ck=$(latest "$name")
  if [ -n "$ck" ]; then
    [ "${ck##*_}" -ge "$total" ] && { say "$name: already at step ${ck##*_}"; return; }
    resume="runner.resume_dir=$ck algorithm.resume_load_replay=True $NO_WARMUP"
  elif [ -n "$init" ]; then
    resume="runner.resume_dir=$init algorithm.resume_load_replay=True $NO_WARMUP"
  fi
  local log="$RLT/stage2/$name/$(date +%Y%m%d-%H%M%S)"; mkdir -p "$log"
  say "train $name to step $total  (log: $log/run.log)"
  need "$TOKEN"
  # Hydra takes the last value of a repeated key, so $resume (NO_WARMUP) overrides $WARMUP on resume.
  ( activate "$VENV_VLA"; cd "$RLINF"
    export REPO_PATH="$RLINF" EMBODIED_PATH="$RLINF/examples/embodiment" PYTHONPATH="$RLINF" ROBOT_PLATFORM=LIBERO LIBERO_TYPE=standard
    python "$EMBODIED_PATH/train_embodied_agent.py" --config-path "$EMBODIED_PATH/config" --config-name libero_10_smolvla_rlt_stage2 \
      runner.logger.log_path="$log" runner.logger.experiment_name="$name" runner.max_epochs="$total" \
      $(FEAT_ARGS) rollout.rlt_feature_model.smolvla.noise_seed="$seed" env.train.seed="$seed" \
      env.train.total_num_envs="${TRAIN_ENVS:-3}" $COMMON_TRAIN "$@" $resume ) > "$log/run.log" 2>&1 \
    || die "$name failed (see $log/run.log). Run the same command again to resume from the last checkpoint."
}

# ckpt <name> <step>
ckpt() {
  local d; d=$(ls -d "$RLT/stage2/$1"/*/"$1"/checkpoints/global_step_"$2" 2>/dev/null | tail -1) || true
  [ -n "$d" ] || die "no checkpoint of $1 at step $2"
  echo "$d"
}
weights() { echo "$(ckpt "$1" "$2")/actor/model_state_dict/full_weights.pt"; }

actor_d() {
  train_actor d_utd1 250 910000 "" $WARMUP $GRASP1 algorithm.rlt_schedule.max_updates_per_train_step=40
  local init; init=$(ckpt d_utd1 250)
  train_actor d_utd5 500 910000 "$init" $WARMUP $GRASP1 $UTD5
}
actor_g() {
  local init; init=$(ckpt d_utd5 500)
  train_actor g 750 960000 "$init" $WARMUP $GRASP2 $UTD5 actor.model.fixed_std=0.05
}
actor_h() {
  local pre; pre=$(weights g 750)
  train_actor h 400 960000 "" $WARMUP $GRASP2 $UTD5 actor.model.fixed_std=0.05 \
    env.train.rlt_policy_switch.actor_phase=1 env.train.rlt_policy_switch.pre_actor=True \
    rollout.rlt_pre_actor.ckpt_path="$pre"
}

# rlt_eval <name> [overrides...]
rlt_eval() {
  local name=$1; shift
  local log="$LOGDIR/eval_${name}_seed$EVAL_SEED.log"
  say "evaluate $name  (log: $log)"
  need "$TOKEN"
  ( activate "$VENV_VLA"; cd "$RLINF"
    bash evaluations/run_eval.sh libero libero_10_smolvla_rlt_eval $(FEAT_ARGS) \
      rollout.rlt_feature_model.smolvla.noise_seed="$EVAL_SEED" \
      env.eval.total_num_envs=2 env.eval.max_steps_per_rollout_epoch=13000 \
      env.eval.video_cfg.save_video=True +env.eval.video_cfg.fps=10 "$@" ) > "$log" 2>&1
  show_success "$log"
}
evaluate() {
  local h pre; h=$(weights h 400); pre=$(weights g 750)
  rlt_eval rlt_H runner.ckpt_path="$h" env.eval.rlt_policy_switch.num_phases=2 \
    env.eval.rlt_policy_switch.actor_phase=1 env.eval.rlt_policy_switch.pre_actor=True rollout.rlt_pre_actor.ckpt_path="$pre"
}
eval_base() { rlt_eval rlt_base env.eval.rlt_policy_switch.enable=False; }

case "${1:-all}" in
  features) features ;; token) token ;; actor_d) actor_d ;; actor_g) actor_g ;; actor_h) actor_h ;;
  eval) evaluate ;; eval_base) eval_base ;;
  all) features; token; actor_d; actor_g; actor_h; eval_base; evaluate ;;
  *) die "unknown step: $1" ;;
esac
say "RL Token step done: ${1:-all}"
