#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

if [[ -d .venv ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

export MUJOCO_GL="${MUJOCO_GL:-egl}"
export STABLEWM_HOME="${STABLEWM_HOME:-$(pwd)/.cache/stablewm}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-8}"

OUT="${OUT:-results/analysis/trm_hard_n100_nooverlap_multiseed_20260611}"
CACHE_DIR="${CACHE_DIR:-$(pwd)/.cache/stablewm}"
MANIFEST="${MANIFEST:-results/analysis/tworoom_cross_model_probe_control/manifests_fullcache/matched_hard_n100_seed44.csv}"
POLICY_ROOT="${POLICY_ROOT:-.cache/stablewm_numproj_aligned_go25_b50_v1}"
POLICY_PREFIX="${POLICY_PREFIX:-tworoom_aligned_e10_h1_go25_b50_nsteps10_lewm_dim192_lambda0p1_numproj512_seed}"

EVAL_BUDGET="${EVAL_BUDGET:-50}"
EVAL_SEED="${EVAL_SEED:-44}"
SOLVER_SEED="${SOLVER_SEED:-44}"
SOLVER_STEPS="${SOLVER_STEPS:-10}"
SOLVER_SAMPLES="${SOLVER_SAMPLES:-300}"
SOLVER_TOPK="${SOLVER_TOPK:-30}"
NUM_CANDIDATES="${NUM_CANDIDATES:-300}"
CANDIDATE_SEED="${CANDIDATE_SEED:-123}"
EXPECTED_ROWS="${EXPECTED_ROWS:-632749}"
SEEDS="${SEEDS:-3072 3073 3074}"
LABELS="${LABELS:-}"
LIMIT="${LIMIT:-}"
LIMIT_ARG=()
if [[ -n "$LIMIT" ]]; then
  LIMIT_ARG=(--limit "$LIMIT")
fi

mkdir -p "$OUT"

echo "[trm-nooverlap] output: $OUT"
echo "[trm-nooverlap] seeds: $SEEDS"
echo "[trm-nooverlap] labels: ${LABELS:-all}"
echo "[trm-nooverlap] manifest: $MANIFEST"
echo "[trm-nooverlap] cuda visible devices: ${CUDA_VISIBLE_DEVICES:-unset}"

want_label() {
  local label="$1"
  if [[ -z "$LABELS" ]]; then
    return 0
  fi
  for item in $LABELS; do
    if [[ "$item" == "$label" ]]; then
      return 0
    fi
  done
  return 1
}

policy_for_seed() {
  local seed="$1"
  printf "%s/%s%s" "$POLICY_ROOT" "$POLICY_PREFIX" "$seed"
}

train_temporal_head() {
  local seed="$1"
  local policy="$2"
  local train_dir="$3"
  local shuffle_flag="$4"
  if [[ -f "$train_dir/pair_distance_head.pt" && -f "$train_dir/pair_distance_head_summary.json" ]]; then
    echo "[trm-nooverlap] skip train seed $seed $(basename "$train_dir")"
    return
  fi
  echo "[trm-nooverlap] train seed $seed $(basename "$train_dir")"
  python scripts/analysis/train_tworoom_pair_distance_head.py \
    --policy "$policy" \
    --cache-dir "$CACHE_DIR" \
    --target temporal \
    --pair-sampling balanced-temporal \
    --exclude-manifest "$MANIFEST" \
    --exclude-manifest-mode episodes \
    --train-pairs "${TRAIN_PAIRS:-100000}" \
    --val-pairs "${VAL_PAIRS:-10000}" \
    --epochs "${EPOCHS:-20}" \
    --seed "$seed" \
    --output-dir "$train_dir" \
    $shuffle_flag
}

eval_metric() {
  local seed_out="$1"
  local label="$2"
  local cost_mode="$3"
  shift 3
  local dir="$seed_out/eval_$label"
  if [[ -f "$dir/summary_metrics.json" ]]; then
    echo "[trm-nooverlap] skip eval $(basename "$seed_out") $label"
    return
  fi
  echo "[trm-nooverlap] eval $(basename "$seed_out") $label ($cost_mode)"
  python scripts/analysis/run_tworoom_extra_metric_eval.py \
    --mode eval \
    --manifest "$MANIFEST" \
    --policy "$POLICY" \
    --cache-dir "$CACHE_DIR" \
    --expected-dataset-rows "$EXPECTED_ROWS" \
    --cost-mode "$cost_mode" \
    --output-dir "$dir" \
    --eval-budget "$EVAL_BUDGET" \
    --eval-seed "$EVAL_SEED" \
    --solver-seed "$SOLVER_SEED" \
    --solver-n-steps "$SOLVER_STEPS" \
    --solver-num-samples "$SOLVER_SAMPLES" \
    --solver-topk "$SOLVER_TOPK" \
    "${LIMIT_ARG[@]}" \
    "$@"
}

rank_metric() {
  local seed_out="$1"
  local label="$2"
  local cost_mode="$3"
  shift 3
  local dir="$seed_out/rank_$label"
  if [[ -f "$dir/candidate_ranking_summary.csv" ]]; then
    echo "[trm-nooverlap] skip rank $(basename "$seed_out") $label"
    return
  fi
  echo "[trm-nooverlap] rank $(basename "$seed_out") $label ($cost_mode)"
  python scripts/analysis/run_tworoom_extra_metric_eval.py \
    --mode rank \
    --manifest "$MANIFEST" \
    --policy "$POLICY" \
    --cache-dir "$CACHE_DIR" \
    --expected-dataset-rows "$EXPECTED_ROWS" \
    --cost-mode "$cost_mode" \
    --output-dir "$dir" \
    --num-candidates "$NUM_CANDIDATES" \
    --candidate-seed "$CANDIDATE_SEED" \
    --solver-seed "$SOLVER_SEED" \
    --solver-n-steps "$SOLVER_STEPS" \
    --solver-num-samples "$SOLVER_SAMPLES" \
    --solver-topk "$SOLVER_TOPK" \
    "${LIMIT_ARG[@]}" \
    "$@"
}

for seed in $SEEDS; do
  seed_out="$OUT/seed${seed}"
  mkdir -p "$seed_out"
  POLICY="$(policy_for_seed "$seed")"
  TRUE_DIR="$seed_out/train_nooverlap_true"
  SHUFFLE_DIR="$seed_out/train_nooverlap_shuffled"

  echo "[trm-nooverlap] seed $seed policy: $POLICY"
  train_temporal_head "$seed" "$POLICY" "$TRUE_DIR" ""
  train_temporal_head "$seed" "$POLICY" "$SHUFFLE_DIR" "--shuffle-train-labels"

  want_label raw_latent && eval_metric "$seed_out" raw_latent latent
  want_label nooverlap_temporal && eval_metric "$seed_out" nooverlap_temporal extra-pair-head --metric-checkpoint "$TRUE_DIR/pair_distance_head.pt"
  want_label nooverlap_shuffled && eval_metric "$seed_out" nooverlap_shuffled extra-pair-head --metric-checkpoint "$SHUFFLE_DIR/pair_distance_head.pt"

  want_label raw_latent && rank_metric "$seed_out" raw_latent latent
  want_label nooverlap_temporal && rank_metric "$seed_out" nooverlap_temporal extra-pair-head --metric-checkpoint "$TRUE_DIR/pair_distance_head.pt"
  want_label nooverlap_shuffled && rank_metric "$seed_out" nooverlap_shuffled extra-pair-head --metric-checkpoint "$SHUFFLE_DIR/pair_distance_head.pt"
done

python scripts/analysis/summarize_trm_hard_n100_nooverlap_multiseed.py \
  --output-dir "$OUT" \
  --manifest "$MANIFEST" \
  --seeds $SEEDS \
  --eval-budget "$EVAL_BUDGET" \
  --solver-num-samples "$SOLVER_SAMPLES" \
  --solver-n-steps "$SOLVER_STEPS" \
  --solver-topk "$SOLVER_TOPK" \
  --num-candidates "$NUM_CANDIDATES"

echo "[trm-nooverlap] done: $OUT/summary.md"
