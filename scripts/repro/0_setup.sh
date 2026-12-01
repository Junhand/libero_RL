#!/usr/bin/env bash
# One-time setup. Usage: bash scripts/repro/0_setup.sh [all|rlinf|venvs|models|check]
# Needs: Linux + NVIDIA GPU, git, uv, pixi. gemma-3-270m is gated: accept its license on Hugging Face and run
# `pixi run hf auth login` first.
set -euo pipefail
source "$(dirname "$0")/env.sh"
export HF_HUB_OFFLINE=0
cd "$ROOT"

rlinf() {
  git submodule update --init --recursive
  bash patches/apply_rlinf_patches.sh
}

venvs() {
  cd "$RLINF"
  [ -d .venv ] || bash requirements/install.sh embodied --model openpi --env libero
  if [ ! -d .venv-smolvla ]; then
    bash requirements/install.sh embodied --model pi0_fast --env libero --venv .venv-smolvla --python 3.12.11
  fi
  ( activate "$VENV_VLA"; uv pip install 'num2words>=0.5.14,<0.6.0' )
  # LIBERO asks a question on first import; answer it once so non-interactive runs do not fail.
  [ -f "$HOME/.libero/config.yaml" ] || ( activate "$VENV_VLA"; echo n | python -c 'import libero.libero' )
  cd "$ROOT"
  pixi install -e lerobot-v21
}

models() {
  dl() { pixi run hf download "$1" --local-dir "$MODELS/$2"; }
  dl lerobot/smolvla_libero                 smolvla_libero
  dl HuggingFaceTB/SmolVLM2-500M-Video-Instruct SmolVLM2-500M-Video-Instruct
  dl google/siglip2-so400m-patch14-224      siglip2-so400m-patch14-224   # RECAP value model
  dl google/siglip-so400m-patch14-384       siglip-so400m-patch14-384    # STEAM critic
  dl google/gemma-3-270m                    gemma-3-270m                 # both critics
  pixi run hf download RLinf/RECAP-Libero10-Task0-48succ-Data --repo-type dataset \
    --include "libero10_task0_sft/*" --local-dir "$DATA"
  [ -d "$SFT" ] || pixi run python scripts/repro/make_sft_target3.py --src "$SFT_ALL" --dst "$SFT" --task "$TASK"
}

check() { bash scripts/preflight_collect_env.sh || say "preflight reported problems; fix them before collecting"; }

case "${1:-all}" in
  rlinf) rlinf ;; venvs) venvs ;; models) models ;; check) check ;;
  all) rlinf; venvs; models ;;
  *) die "unknown step: $1" ;;
esac
say "setup done: ${1:-all}"
