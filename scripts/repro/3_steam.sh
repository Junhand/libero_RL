#!/usr/bin/env bash
# STEAM on SmolVLA (reported best: success_once 0.52, "experiment P").
# Usage: bash scripts/repro/3_steam.sh [all|critic|advantage|v30|train|eval]
# env: MB_CRITIC (8), MB_POLICY (8): micro batch sizes (24 GB GPU).
set -euo pipefail
source "$(dirname "$0")/env.sh"
CONFIG=libero10_task0_recap_smolvla
TAG=n32e2000
ADVFILE=meta/advantages_${TAG}_endfix.parquet
STEAM="$RLINF/examples/offline_rl/advantage_labeling/steam"

value_env() {
  activate "$VENV_VALUE"
  export REPO_PATH="$RLINF" OFFLINE_RL_CONFIG="$RLINF/examples/offline_rl/config" PYTHONPATH="$RLINF:${PYTHONPATH:-}"
}

critic() {
  need "$SFT" "$TRAIN"
  # Trained on successful episodes only: 3 human demos (weight 4) + the successful rollouts.
  ( value_env; cd "$STEAM"
    python train_steam.py --config-path "$OFFLINE_RL_CONFIG" --config-name steam_value_model_sft \
      runner.logger.log_path="$RLINF/logs/steam_sft/repro-$(date +%Y%m%d-%H%M%S)" runner.logger.experiment_name=repro_steam_critic \
      "data.train_data_paths=[{dataset_path:$SFT,type:sft,weight:4.0},{dataset_path:$TRAIN,type:rollout,weight:1.0}]" \
      "data.camera_keys=[image,wrist_image]" data.k=32 data.only_success=true +data.length_scale_enabled=true \
      data.train_num_workers=4 data.prefetch_factor=2 \
      actor.model.vision_repo_id="$MODELS/siglip-so400m-patch14-384" \
      actor.model.language_repo_id="$MODELS/gemma-3-270m" actor.model.tokenizer_path="$MODELS/gemma-3-270m" \
      actor.micro_batch_size="${MB_CRITIC:-8}" actor.global_batch_size=64 \
      actor.optim.lr_warmup_steps=50 actor.optim.total_training_steps=2000 \
      runner.max_steps=2000 runner.save_interval=500 )
}

advantage() {
  local ck; ck=$(find_ckpt repro_steam_critic 2000); [ -n "$ck" ] || die "no STEAM critic checkpoint (step 2000)"
  need "$SFT" "$TRAIN_ADV"
  ( value_env; cd "$STEAM/process"
    python compute_advantages_ensemble.py --config-path "$OFFLINE_RL_CONFIG" --config-name steam_compute_advantages_ensemble \
      "data.train_data_paths=[{dataset_path:$SFT,type:sft},{dataset_path:$TRAIN_ADV,type:rollout}]" \
      "data.camera_keys=[image,wrist_image]" data.k=32 \
      advantage.value_checkpoint="$ck/actor" advantage.batch_size=16 advantage.num_dataloader_workers_per_gpu=4 \
      advantage.label_mode=quantile advantage.rollout_quantile=0.3 advantage.expert_quantile=0.8 advantage.tag=$TAG
    python "$ROOT/scripts/repro/steam_endfix.py" --tag $TAG --sft "$SFT" --rollout "$TRAIN_ADV" )
}

v30() {
  local d
  for d in "$SFT" "$TRAIN_ADV"; do
    [ -d "$DATA/v30/$(basename "$d")" ] || bash "$ROOT/scripts/convert_rlinf_to_lerobot_v30.sh" "$d" "$DATA/v30/$(basename "$d")"
  done
}

# sft <experiment name> <max steps> <save interval> <total training steps> [extra]
sft() {
  local name=$1 steps=$2 save=$3 total=$4; shift 4
  local list="data.train_data_paths=[{dataset_path:$DATA/v30/$(basename "$SFT"),advantages_path:$SFT/$ADVFILE,weight:1.0},{dataset_path:$DATA/v30/$(basename "$TRAIN_ADV"),advantages_path:$TRAIN_ADV/$ADVFILE,weight:1.0}]"
  ( activate "$VENV_VLA"; cd "$ROOT"
    bash scripts/run_rlinf_vla_sft.sh $CONFIG "$list" runner.logger.experiment_name="$name" \
      actor.model.model_path="$SMOLVLA" actor.model.smolvla.vlm_model_name="$VLM" \
      actor.fsdp_config.use_orig_params=true actor.model.precision=fp32 \
      actor.micro_batch_size="${MB_POLICY:-8}" actor.global_batch_size=256 data.num_workers=4 \
      data.balance_dataset_weights=false runner.max_steps="$steps" runner.save_interval="$save" \
      actor.optim.total_training_steps="$total" actor.optim.lr_warmup_steps=30 "$@" )
}

# phase <experiment name> <final step> <init checkpoint or ""> <save interval> <total steps> [extra]: skips or resumes
phase() {
  local name=$1 final=$2 init=$3; shift 3
  local ck; ck=$(find_ckpt "$name")
  if [ -n "$ck" ] && [ "${ck##*_}" -ge "$final" ]; then say "$name: already at step ${ck##*_}"; return; fi
  ck=${ck:-$init}
  sft "$name" "$final" "$@" ${ck:+"+runner.resume_dir=$ck"}
}

train() {
  need "$SFT/$ADVFILE" "$TRAIN_ADV/$ADVFILE" "$DATA/v30/$(basename "$TRAIN_ADV")"
  phase repro_steam_p1 1000 "" 500 2000          # steps 1-1000: advantage-conditioned SFT
  local first; first=$(find_ckpt repro_steam_p1 1000); [ -n "$first" ] || die "phase 1 did not reach step 1000"
  # steps 1001-1450: positive frames only, without the advantage prompt
  phase repro_steam_p2 1450 "$first" 150 1450 +data.positive_only=true data.unconditional_prob=1.0
}

evaluate() {
  local ck; ck=$(find_ckpt repro_steam_p2 1450); [ -n "$ck" ] || die "no STEAM policy checkpoint (step 1450)"
  eval_vla steam_P_step1450 runner.ckpt_path="$ck/actor/model_state_dict/full_weights.pt" \
    rollout.model.smolvla.advantage_prompt=false
}

case "${1:-all}" in
  critic) critic ;; advantage) advantage ;; v30) v30 ;; train) train ;; eval) evaluate ;;
  all) critic; advantage; v30; train; evaluate ;;
  *) die "unknown step: $1" ;;
esac
say "STEAM step done: ${1:-all}"
