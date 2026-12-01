#!/usr/bin/env bash
# RECAP on SmolVLA (reported best: success_once 0.50).
# Usage: bash scripts/repro/2_recap.sh [all|returns|critic|advantage|v30|train|eval]
# env: MB_CRITIC (16), MB_POLICY (16): micro batch sizes (48 GB GPU). Use smaller values on smaller GPUs.
set -euo pipefail
source "$(dirname "$0")/env.sh"
CONFIG=libero10_task0_recap_smolvla
ADV_TAG=fail300_N10_q30
ADVFILE=meta/advantages_$ADV_TAG.parquet
LABELING="$RLINF/examples/offline_rl/advantage_labeling/recap"

# RLinf's run_compute_*.sh re-evaluate the command line and break Hydra list overrides, so call python directly.
value_env() {
  activate "$VENV_VALUE"
  export REPO_PATH="$RLINF" OFFLINE_RL_CONFIG="$RLINF/examples/offline_rl/config" PYTHONPATH="$RLINF:${PYTHONPATH:-}"
}
gemma_args() {
  local p=$1
  echo "$p.siglip_path=$MODELS/siglip2-so400m-patch14-224 $p.gemma3_path=$MODELS/gemma-3-270m $p.tokenizer_path=$MODELS/gemma-3-270m"
}

returns() {
  need "$SFT_ALL" "$SFT" "$TRAIN" "$TRAIN_ADV" "$EVAL"
  ( value_env; cd "$LABELING/process"
    python compute_returns.py --config-path "$OFFLINE_RL_CONFIG" --config-name recap_compute_returns \
      "data.train_data_paths=[{dataset_path:$SFT_ALL,type:sft},{dataset_path:$SFT,type:sft},{dataset_path:$TRAIN,type:rollout},{dataset_path:$TRAIN_ADV,type:rollout},{dataset_path:$EVAL,type:rollout}]" \
      data.gamma=1.0 data.failure_reward=-300.0 data.tag=fail300 data.num_workers=8 )
}

critic() {
  need "$TRAIN/meta/returns_fail300.parquet" "$EVAL/meta/returns_fail300.parquet"
  local common="robot_type:libero,model_type:pi05"
  ( value_env; cd "$LABELING"
    python train_value.py --config-path "$OFFLINE_RL_CONFIG" --config-name recap_value_model_sft \
      runner.logger.log_path="$RLINF/logs/value_sft/repro-$(date +%Y%m%d-%H%M%S)" runner.logger.experiment_name=repro_recap_critic \
      "data.train_data_paths=[{dataset_path:$SFT_ALL,type:sft,weight:1.0,$common},{dataset_path:$TRAIN,type:rollout,weight:1.0,$common}]" \
      "data.eval_data_paths=[{dataset_path:$EVAL,max_samples:900,$common}]" data.tag=fail300 \
      $(gemma_args actor.model) \
      actor.micro_batch_size="${MB_CRITIC:-16}" actor.global_batch_size=256 \
      runner.max_steps=4000 runner.save_interval=1000 runner.val_check_interval=1000 )
}

advantage() {
  local ck; ck=$(find_ckpt repro_recap_critic 4000); [ -n "$ck" ] || die "no RECAP critic checkpoint (step 4000)"
  ( value_env; cd "$LABELING/process"
    python compute_advantages.py --config-path "$OFFLINE_RL_CONFIG" --config-name recap_compute_advantages \
      "data.train_data_paths=[{dataset_path:$SFT,robot_type:libero,type:sft,weight:1.0},{dataset_path:$TRAIN_ADV,robot_type:libero,type:rollout,weight:1.0}]" \
      data.advantage_lookahead_step=10 data.gamma=1.0 \
      advantage.value_checkpoint="$ck/actor/model_state_dict" advantage.positive_quantile=0.3 \
      advantage.returns_tag=fail300 advantage.tag=$ADV_TAG \
      advantage.batch_size=64 advantage.num_dataloader_workers_per_gpu=4 \
      $(gemma_args advantage.model) )
}

v30() {
  local d
  for d in "$SFT" "$TRAIN_ADV"; do
    [ -d "$DATA/v30/$(basename "$d")" ] || bash "$ROOT/scripts/convert_rlinf_to_lerobot_v30.sh" "$d" "$DATA/v30/$(basename "$d")"
  done
}

# sft <experiment name> <max steps> <save interval> <balance_dataset_weights> [extra]
sft() {
  local name=$1 steps=$2 save=$3 balance=$4; shift 4
  local list="data.train_data_paths=[{dataset_path:$DATA/v30/$(basename "$SFT"),advantages_path:$SFT/$ADVFILE,weight:1.0},{dataset_path:$DATA/v30/$(basename "$TRAIN_ADV"),advantages_path:$TRAIN_ADV/$ADVFILE,weight:1.0}]"
  ( activate "$VENV_VLA"; cd "$ROOT"
    bash scripts/run_rlinf_vla_sft.sh $CONFIG "$list" runner.logger.experiment_name="$name" \
      actor.model.model_path="$SMOLVLA" actor.model.smolvla.vlm_model_name="$VLM" \
      actor.fsdp_config.use_orig_params=true actor.model.precision=fp32 \
      actor.micro_batch_size="${MB_POLICY:-16}" actor.global_batch_size=256 data.num_workers=4 \
      data.balance_dataset_weights="$balance" runner.max_steps="$steps" runner.save_interval="$save" \
      actor.optim.total_training_steps=2000 actor.optim.lr_warmup_steps=100 "$@" )
}

# phase <experiment name> <final step> <init checkpoint or ""> <save interval> <balance>: skips or resumes if already started
phase() {
  local name=$1 final=$2 init=$3; shift 3
  local ck; ck=$(find_ckpt "$name")
  if [ -n "$ck" ] && [ "${ck##*_}" -ge "$final" ]; then say "$name: already at step ${ck##*_}"; return; fi
  ck=${ck:-$init}
  sft "$name" "$final" "$@" ${ck:+"+runner.resume_dir=$ck"}
}

train() {
  need "$SFT/$ADVFILE" "$TRAIN_ADV/$ADVFILE" "$DATA/v30/$(basename "$TRAIN_ADV")"
  phase repro_recap_p1 1000 "" 500 true          # steps 1-1000: sft : rollout = 50 : 50
  local first; first=$(find_ckpt repro_recap_p1 1000); [ -n "$first" ] || die "phase 1 did not reach step 1000"
  phase repro_recap_p2 2000 "$first" 500 false   # steps 1001-2000: every frame weighted equally
}

evaluate() {
  local ck; ck=$(find_ckpt repro_recap_p2 2000); [ -n "$ck" ] || die "no RECAP policy checkpoint (step 2000)"
  # The reported 0.50 was measured WITHOUT the advantage prompt (0.48 with it).
  local p
  for p in false true; do
    eval_vla "recap_step2000_prompt_$p" runner.ckpt_path="$ck/actor/model_state_dict/full_weights.pt" \
      rollout.model.smolvla.advantage_prompt=$p
  done
}

case "${1:-all}" in
  returns) returns ;; critic) critic ;; advantage) advantage ;; v30) v30 ;; train) train ;; eval) evaluate ;;
  all) returns; critic; advantage; v30; train; evaluate ;;
  *) die "unknown step: $1" ;;
esac
say "RECAP step done: ${1:-all}"
