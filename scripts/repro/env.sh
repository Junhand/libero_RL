# Common settings of the reproduction scripts (sourced by scripts/repro/*.sh; not run directly).
# Every value can be overridden by an environment variable.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RLINF="$ROOT/RLinf"
DATA="${DATA:-$ROOT/data/smolvla_recap}"
MODELS="${MODELS:-$ROOT/models}"
OUT="${OUT:-$ROOT/outputs}"          # logs, evaluation results, RL Token features and checkpoints
LOGDIR="$OUT/logs"; mkdir -p "$LOGDIR"

TASK="put both the alphabet soup and the tomato sauce in the basket"
SFT_ALL="$DATA/libero10_task0_sft"               # human demos, 10 tasks x 3
SFT="$DATA/libero10_task0_sft_target3"           # human demos of Task 0 only (3 episodes)
TRAIN="$DATA/libero10_task0_train"               # all collected rollouts (about 4,100 episodes)
TRAIN_ADV="$DATA/libero10_task0_train_adv"       # subset that gets advantage labels (first ADV_ROUNDS rounds)
EVAL="$DATA/libero10_task0_eval"                 # held-out rollouts (about 64 episodes)

SMOLVLA="$MODELS/smolvla_libero"
VLM="$MODELS/SmolVLM2-500M-Video-Instruct"
VENV_VLA="$RLINF/.venv-smolvla"      # policy training, evaluation, collection
VENV_VALUE="$RLINF/.venv"            # critics (RECAP value model, STEAM)

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export RAY_memory_usage_threshold="${RAY_memory_usage_threshold:-0.98}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export MUJOCO_GL="${MUJOCO_GL:-egl}" PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"

say() { echo "[$(date '+%F %T')] $*"; }
die() { echo "ERROR: $*" >&2; exit 1; }
need() { local p; for p in "$@"; do [ -e "$p" ] || die "not found: $p  (run the previous step first)"; done; }
activate() { need "$1/bin/activate"; set +u; source "$1/bin/activate"; set -u; }

# Newest global_step_N directory below RLinf/logs for an experiment name; with a 2nd argument, exactly that step.
find_ckpt() {
  local name=$1 step=${2:-}
  { find "$RLINF/logs" -type d -path "*/$name/checkpoints/global_step_${step:-*}" -prune 2>/dev/null || true; } \
    | awk -F'global_step_' '{print $NF, $0}' | sort -k1,1n | tail -1 | cut -d' ' -f2-
}

# Success rate of Task 0 on its 50 fixed initial states (2 envs x 25 passes).
#   eval_vla <name> [hydra overrides...]
eval_vla() {
  local name=$1; shift
  local log="$LOGDIR/eval_$name.log"
  say "evaluate $name  (log: $log)"
  ( activate "$VENV_VLA"; cd "$RLINF"
    bash evaluations/run_eval.sh libero libero_10_smolvla_eval \
      rollout.model.model_path="$SMOLVLA" rollout.model.smolvla.vlm_model_name="$VLM" \
      '+env.eval.task_id_filter=[0]' env.eval.total_num_envs=2 env.eval.max_steps_per_rollout_epoch=13000 \
      "$@" ) > "$log" 2>&1
  show_success "$log"
}
show_success() { grep -aoE "eval/success_once'?[^0-9]*[0-9.]+" "$1" | tail -1 || die "no success_once in $1"; }
