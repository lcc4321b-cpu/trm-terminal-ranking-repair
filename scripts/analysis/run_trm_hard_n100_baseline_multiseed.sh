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

OUT="${OUT:-results/analysis/trm_hard_n100_baseline_multiseed_20260608}"
CACHE_DIR="${CACHE_DIR:-$(pwd)/.cache/stablewm}"
MANIFEST="${MANIFEST:-results/analysis/tworoom_cross_model_probe_control/manifests_fullcache/matched_hard_n100_seed44.csv}"
POLICY_ROOT="${POLICY_ROOT:-.cache/stablewm_numproj_aligned_go25_b50_v1}"
POLICY_PREFIX="${POLICY_PREFIX:-tworoom_aligned_e10_h1_go25_b50_nsteps10_lewm_dim192_lambda0p1_numproj512_seed}"
LATENT_STATS_ROOT="${LATENT_STATS_ROOT:-results/analysis/tworoom_cross_model_probe_control/mechanism_fullcache/latent_stats}"
XY_PROBE_ROOT="${XY_PROBE_ROOT:-results/analysis/tworoom_cross_model_probe_control/mechanism_fullcache/xy_probe}"
TEMPORAL_ROOT="${TEMPORAL_ROOT:-results/analysis/tworoom_cross_model_probe_control/mechanism_fullcache/temporal_pair_head_balanced}"
SHUFFLE_ROOT_3072="${SHUFFLE_ROOT_3072:-results/analysis/tworoom_cross_model_probe_control/mechanism_fullcache/temporal_shuffle_control}"
SHUFFLE_ROOT_MULTI="${SHUFFLE_ROOT_MULTI:-results/analysis/tworoom_cross_model_probe_control/mechanism_fullcache/temporal_shuffle_control_multiseed_v2/lewm_multiseed}"
REUSE_SEED3072_RANDOM="${REUSE_SEED3072_RANDOM:-results/analysis/trm_extra_reviews_20260606/train_random}"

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

echo "[trm-hard-n100] output: $OUT"
echo "[trm-hard-n100] seeds: $SEEDS"
echo "[trm-hard-n100] labels: ${LABELS:-all}"
echo "[trm-hard-n100] manifest: $MANIFEST"
echo "[trm-hard-n100] cuda visible devices: ${CUDA_VISIBLE_DEVICES:-unset}"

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

latent_stats_for_seed() {
  local seed="$1"
  printf "%s/lewm_np512_seed%s/latent_stats.npz" "$LATENT_STATS_ROOT" "$seed"
}

xy_probe_for_seed() {
  local seed="$1"
  printf "%s/lewm_np512_seed%s/xy_probe.npz" "$XY_PROBE_ROOT" "$seed"
}

temporal_head_for_seed() {
  local seed="$1"
  printf "%s/lewm%s_balanced_temporal_pairs100000_maxdtall_e20/pair_distance_head.pt" "$TEMPORAL_ROOT" "$seed"
}

shuffle_head_for_seed() {
  local seed="$1"
  if [[ "$seed" == "3072" ]]; then
    printf "%s/lewm3072_balanced_temporal_shuffle_pairs100000_maxdtall_e20/pair_distance_head.pt" "$SHUFFLE_ROOT_3072"
  else
    printf "%s/lewm%s_balanced_temporal_shuffle_pairs100000_maxdtall_e20/pair_distance_head.pt" "$SHUFFLE_ROOT_MULTI" "$seed"
  fi
}

train_random_metrics() {
  local seed="$1"
  local policy="$2"
  local train_dir="$3"
  if [[ "$seed" == "3072" && -f "$REUSE_SEED3072_RANDOM/metric_baseline_summary.json" ]]; then
    return
  fi
  if [[ ! -f "$train_dir/metric_baseline_summary.json" ]]; then
    echo "[trm-hard-n100] train random geodesic baselines seed $seed"
    python scripts/analysis/train_tworoom_extra_metric_baselines.py \
      --policy "$policy" \
      --cache-dir "$CACHE_DIR" \
      --coverage random \
      --sample-rows "${RANDOM_SAMPLE_ROWS:-30000}" \
      --train-pairs "${RANDOM_TRAIN_PAIRS:-100000}" \
      --val-pairs "${RANDOM_VAL_PAIRS:-10000}" \
      --epochs "${RANDOM_EPOCHS:-20}" \
      --torch-threads "${TORCH_THREADS:-8}" \
      --seed "$seed" \
      --output-dir "$train_dir"
  fi
}

eval_metric() {
  local seed_out="$1"
  local label="$2"
  local cost_mode="$3"
  shift 3
  local dir="$seed_out/eval_$label"
  if [[ -f "$dir/summary_metrics.json" ]]; then
    echo "[trm-hard-n100] skip eval $(basename "$seed_out") $label"
    return
  fi
  echo "[trm-hard-n100] eval $(basename "$seed_out") $label ($cost_mode)"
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
    echo "[trm-hard-n100] skip rank $(basename "$seed_out") $label"
    return
  fi
  echo "[trm-hard-n100] rank $(basename "$seed_out") $label ($cost_mode)"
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

eval_oracle() {
  local seed_out="$1"
  local dir="$seed_out/eval_oracle_geodesic"
  if [[ -f "$dir/summary_metrics.json" ]]; then
    echo "[trm-hard-n100] skip eval $(basename "$seed_out") oracle_geodesic"
    return
  fi
  echo "[trm-hard-n100] eval $(basename "$seed_out") oracle_geodesic"
  python scripts/analysis/run_tworoom_oracle_cost_eval.py \
    --manifest "$MANIFEST" \
    --cache-dir "$CACHE_DIR" \
    --expected-dataset-rows "$EXPECTED_ROWS" \
    --cost-mode geometry-geodesic \
    --output-dir "$dir" \
    --eval-budget "$EVAL_BUDGET" \
    --eval-seed "$EVAL_SEED" \
    --solver-seed "$SOLVER_SEED" \
    --solver-n-steps "$SOLVER_STEPS" \
    --solver-num-samples "$SOLVER_SAMPLES" \
    --solver-topk "$SOLVER_TOPK" \
    "${LIMIT_ARG[@]}"
}

for seed in $SEEDS; do
  seed_out="$OUT/seed${seed}"
  mkdir -p "$seed_out"
  POLICY="$(policy_for_seed "$seed")"
  LATENT_STATS="$(latent_stats_for_seed "$seed")"
  XY_PROBE="$(xy_probe_for_seed "$seed")"
  RANDOM_DIR="$seed_out/train_random"
  if [[ "$seed" == "3072" && -f "$REUSE_SEED3072_RANDOM/metric_baseline_summary.json" ]]; then
    RANDOM_DIR="$REUSE_SEED3072_RANDOM"
  else
    train_random_metrics "$seed" "$POLICY" "$RANDOM_DIR"
  fi
  TEMPORAL_HEAD="$(temporal_head_for_seed "$seed")"
  SHUFFLE_HEAD="$(shuffle_head_for_seed "$seed")"

  echo "[trm-hard-n100] seed $seed policy: $POLICY"

  want_label raw_latent && eval_metric "$seed_out" raw_latent latent
  want_label standardized_l2 && eval_metric "$seed_out" standardized_l2 standardized-latent --latent-stats "$LATENT_STATS"
  want_label linear_metric && eval_metric "$seed_out" linear_metric linear-metric --metric-checkpoint "$RANDOM_DIR/linear_metric.pt"
  want_label mahalanobis_metric && eval_metric "$seed_out" mahalanobis_metric mahalanobis-metric --metric-checkpoint "$RANDOM_DIR/mahalanobis_metric.pt"
  want_label decoded_xy && eval_metric "$seed_out" decoded_xy decoded-geodesic --xy-probe "$XY_PROBE"
  want_label pairwise_mlp_trm && eval_metric "$seed_out" pairwise_mlp_trm extra-pair-head --metric-checkpoint "$RANDOM_DIR/pair_distance_head.pt"
  want_label ranking_loss_trm && eval_metric "$seed_out" ranking_loss_trm ranking-head --metric-checkpoint "$RANDOM_DIR/ranking_distance_head.pt"
  want_label temporal_trm && eval_metric "$seed_out" temporal_trm extra-pair-head --metric-checkpoint "$TEMPORAL_HEAD"
  want_label shuffled && eval_metric "$seed_out" shuffled extra-pair-head --metric-checkpoint "$SHUFFLE_HEAD"
  want_label oracle_geodesic && eval_oracle "$seed_out"

  want_label raw_latent && rank_metric "$seed_out" raw_latent latent
  want_label standardized_l2 && rank_metric "$seed_out" standardized_l2 standardized-latent --latent-stats "$LATENT_STATS"
  want_label linear_metric && rank_metric "$seed_out" linear_metric linear-metric --metric-checkpoint "$RANDOM_DIR/linear_metric.pt"
  want_label mahalanobis_metric && rank_metric "$seed_out" mahalanobis_metric mahalanobis-metric --metric-checkpoint "$RANDOM_DIR/mahalanobis_metric.pt"
  want_label decoded_xy && rank_metric "$seed_out" decoded_xy decoded-geodesic --xy-probe "$XY_PROBE"
  want_label pairwise_mlp_trm && rank_metric "$seed_out" pairwise_mlp_trm extra-pair-head --metric-checkpoint "$RANDOM_DIR/pair_distance_head.pt"
  want_label ranking_loss_trm && rank_metric "$seed_out" ranking_loss_trm ranking-head --metric-checkpoint "$RANDOM_DIR/ranking_distance_head.pt"
  want_label temporal_trm && rank_metric "$seed_out" temporal_trm extra-pair-head --metric-checkpoint "$TEMPORAL_HEAD"
  want_label shuffled && rank_metric "$seed_out" shuffled extra-pair-head --metric-checkpoint "$SHUFFLE_HEAD"
done

python scripts/analysis/summarize_trm_hard_n100_baseline_multiseed.py \
  --output-dir "$OUT" \
  --manifest "$MANIFEST" \
  --seeds $SEEDS \
  --eval-budget "$EVAL_BUDGET" \
  --solver-num-samples "$SOLVER_SAMPLES" \
  --solver-n-steps "$SOLVER_STEPS" \
  --solver-topk "$SOLVER_TOPK" \
  --num-candidates "$NUM_CANDIDATES"

echo "[trm-hard-n100] done: $OUT/summary.md"
