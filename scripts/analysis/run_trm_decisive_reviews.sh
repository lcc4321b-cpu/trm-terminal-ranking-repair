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

OUT="${OUT:-results/analysis/trm_decisive_reviews_20260607}"
PREV_OUT="${PREV_OUT:-results/analysis/trm_extra_reviews_20260606}"
CACHE_DIR="${CACHE_DIR:-$(pwd)/.cache/stablewm}"
POLICY="${POLICY:-.cache/stablewm_numproj_aligned_go25_b50_v1/tworoom_aligned_e10_h1_go25_b50_nsteps10_lewm_dim192_lambda0p1_numproj512_seed3072}"
BASE_MANIFEST="${BASE_MANIFEST:-results/analysis/tworoom_cross_model_probe_control/manifests_fullcache/matched_hard_n100_seed44.csv}"
LATENT_STATS="${LATENT_STATS:-results/analysis/tworoom_cross_model_probe_control/mechanism_fullcache/latent_stats/lewm_np512_seed3072/latent_stats.npz}"

EVAL_BUDGET="${EVAL_BUDGET:-50}"
MANIFEST_EVAL_BUDGET="${MANIFEST_EVAL_BUDGET:-50}"
EVAL_SEED="${EVAL_SEED:-44}"
SOLVER_SEED="${SOLVER_SEED:-44}"
SOLVER_STEPS="${SOLVER_STEPS:-10}"
SOLVER_SAMPLES="${SOLVER_SAMPLES:-300}"
SOLVER_TOPK="${SOLVER_TOPK:-30}"
NUM_CANDIDATES="${NUM_CANDIDATES:-300}"
CANDIDATE_SEED="${CANDIDATE_SEED:-123}"
EXPECTED_ROWS="${EXPECTED_ROWS:-632749}"
LAYOUT_VARIANTS="${LAYOUT_VARIANTS:-vertical_door88 vertical_door150 horizontal_door88}"

if [[ "${SMOKE:-0}" == "1" ]]; then
  OUT="${OUT}_smoke"
  EVAL_BUDGET="${SMOKE_EVAL_BUDGET:-8}"
  SOLVER_STEPS="${SMOKE_SOLVER_STEPS:-3}"
  SOLVER_SAMPLES="${SMOKE_SOLVER_SAMPLES:-32}"
  SOLVER_TOPK="${SMOKE_SOLVER_TOPK:-8}"
  NUM_CANDIDATES="${SMOKE_NUM_CANDIDATES:-32}"
  LIMIT_ARG=(--limit "${SMOKE_LIMIT:-5}")
  MANIFEST_NUM_PAIRS="${SMOKE_MANIFEST_NUM_PAIRS:-8}"
  TRAIN_PAIRS="${SMOKE_TRAIN_PAIRS:-2000}"
  VAL_PAIRS="${SMOKE_VAL_PAIRS:-500}"
  EPOCHS="${SMOKE_EPOCHS:-2}"
else
  LIMIT_ARG=()
  MANIFEST_NUM_PAIRS="${MANIFEST_NUM_PAIRS:-100}"
  TRAIN_PAIRS="${BALANCED_TRAIN_PAIRS:-50000}"
  VAL_PAIRS="${BALANCED_VAL_PAIRS:-10000}"
  EPOCHS="${BALANCED_EPOCHS:-15}"
fi

mkdir -p "$OUT"

echo "[trm-decisive] output: $OUT"
echo "[trm-decisive] policy: $POLICY"
echo "[trm-decisive] base manifest: $BASE_MANIFEST"
echo "[trm-decisive] layout variants: $LAYOUT_VARIANTS"
echo "[trm-decisive] cuda visible devices: ${CUDA_VISIBLE_DEVICES:-all}"

train_metric() {
  local coverage="$1"
  local dir="$OUT/train_${coverage//-/_}"
  if [[ -f "$dir/metric_baseline_summary.json" ]]; then
    echo "[trm-decisive] skip train $coverage"
    return
  fi
  echo "[trm-decisive] train $coverage"
  python scripts/analysis/train_tworoom_extra_metric_baselines.py \
    --policy "$POLICY" \
    --cache-dir "$CACHE_DIR" \
    --coverage "$coverage" \
    --sample-rows "${BALANCED_SAMPLE_ROWS:-25000}" \
    --train-pairs "$TRAIN_PAIRS" \
    --val-pairs "$VAL_PAIRS" \
    --epochs "$EPOCHS" \
    --torch-threads "${TORCH_THREADS:-8}" \
    --seed 3072 \
    --output-dir "$dir"
}

metric_dir() {
  local coverage="$1"
  local prev="$PREV_OUT/train_${coverage//-/_}"
  local cur="$OUT/train_${coverage//-/_}"
  if [[ -f "$prev/pair_distance_head.pt" ]]; then
    printf "%s" "$prev"
  else
    train_metric "$coverage" >&2
    printf "%s" "$cur"
  fi
}

eval_extra() {
  local label="$1"
  local cost_mode="$2"
  shift 2
  local dir="$OUT/eval_$label"
  if [[ -f "$dir/summary_metrics.json" ]]; then
    echo "[trm-decisive] skip eval $label"
    return
  fi
  echo "[trm-decisive] eval $label ($cost_mode)"
  python scripts/analysis/run_tworoom_extra_metric_eval.py \
    --mode eval \
    --manifest "$BASE_MANIFEST" \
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

rank_extra() {
  local label="$1"
  local cost_mode="$2"
  shift 2
  local dir="$OUT/rank_$label"
  if [[ -f "$dir/candidate_ranking_summary.csv" ]]; then
    echo "[trm-decisive] skip rank $label"
    return
  fi
  echo "[trm-decisive] rank $label ($cost_mode)"
  python scripts/analysis/run_tworoom_extra_metric_eval.py \
    --mode rank \
    --manifest "$BASE_MANIFEST" \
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

make_layout_manifests() {
  local diag="$OUT/layout_manifests/layout_manifest_diagnostics.json"
  if [[ -f "$diag" ]]; then
    echo "[trm-decisive] skip layout manifest generation"
    return
  fi
  echo "[trm-decisive] generate held-out layout manifests"
  # shellcheck disable=SC2086
  python scripts/analysis/make_tworoom_layout_variant_manifest.py \
    --output-dir "$OUT/layout_manifests" \
    --cache-dir "$CACHE_DIR" \
    --variants $LAYOUT_VARIANTS \
    --num-pairs "$MANIFEST_NUM_PAIRS" \
    --eval-budget "$MANIFEST_EVAL_BUDGET" \
    --seed 607
}

eval_layout() {
  local label="$1"
  local variant="$2"
  local cost_mode="$3"
  shift 3
  local manifest="$OUT/layout_manifests/${variant}_n${MANIFEST_NUM_PAIRS}_seed607.csv"
  local dir="$OUT/layout_${label}_${variant}_eval"
  if [[ -f "$dir/summary_metrics.json" ]]; then
    echo "[trm-decisive] skip layout eval $label $variant"
    return
  fi
  echo "[trm-decisive] layout eval $label $variant ($cost_mode)"
  python scripts/analysis/run_tworoom_layout_variant_eval.py \
    --mode eval \
    --layout-variant "$variant" \
    --manifest "$manifest" \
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
    --require-valid \
    "${LIMIT_ARG[@]}" \
    "$@"
}

rank_layout() {
  local label="$1"
  local variant="$2"
  local cost_mode="$3"
  shift 3
  local manifest="$OUT/layout_manifests/${variant}_n${MANIFEST_NUM_PAIRS}_seed607.csv"
  local dir="$OUT/layout_${label}_${variant}_rank"
  if [[ -f "$dir/candidate_ranking_summary.csv" ]]; then
    echo "[trm-decisive] skip layout rank $label $variant"
    return
  fi
  echo "[trm-decisive] layout rank $label $variant ($cost_mode)"
  python scripts/analysis/run_tworoom_layout_variant_eval.py \
    --mode rank \
    --layout-variant "$variant" \
    --manifest "$manifest" \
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
    --require-valid \
    "${LIMIT_ARG[@]}" \
    "$@"
}

train_metric doorway-balanced

RANDOM_DIR="$(metric_dir random)"
MIXED_DIR="$(metric_dir mixed)"
RARE_DIR="$(metric_dir doorway-rare)"
BALANCED_DIR="$OUT/train_doorway_balanced"

eval_extra coverage_random extra-pair-head --metric-checkpoint "$RANDOM_DIR/pair_distance_head.pt"
eval_extra coverage_mixed extra-pair-head --metric-checkpoint "$MIXED_DIR/pair_distance_head.pt"
eval_extra coverage_doorway_rare extra-pair-head --metric-checkpoint "$RARE_DIR/pair_distance_head.pt"
eval_extra coverage_doorway_balanced extra-pair-head --metric-checkpoint "$BALANCED_DIR/pair_distance_head.pt"

rank_extra coverage_random extra-pair-head --metric-checkpoint "$RANDOM_DIR/pair_distance_head.pt"
rank_extra coverage_mixed extra-pair-head --metric-checkpoint "$MIXED_DIR/pair_distance_head.pt"
rank_extra coverage_doorway_rare extra-pair-head --metric-checkpoint "$RARE_DIR/pair_distance_head.pt"
rank_extra coverage_doorway_balanced extra-pair-head --metric-checkpoint "$BALANCED_DIR/pair_distance_head.pt"

make_layout_manifests

for variant in $LAYOUT_VARIANTS; do
  eval_layout raw_latent "$variant" latent
  eval_layout pairwise_mlp_trm "$variant" extra-pair-head --metric-checkpoint "$RANDOM_DIR/pair_distance_head.pt"
  eval_layout hybrid_pairwise_mlp "$variant" latent-plus-extra-pair-head --metric-checkpoint "$RANDOM_DIR/pair_distance_head.pt" --hybrid-weight 1.0

  rank_layout raw_latent "$variant" latent
  rank_layout pairwise_mlp_trm "$variant" extra-pair-head --metric-checkpoint "$RANDOM_DIR/pair_distance_head.pt"
  rank_layout hybrid_pairwise_mlp "$variant" latent-plus-extra-pair-head --metric-checkpoint "$RANDOM_DIR/pair_distance_head.pt" --hybrid-weight 1.0
done

python scripts/analysis/summarize_trm_decisive_reviews.py \
  --output-dir "$OUT" \
  --manifest "$BASE_MANIFEST" \
  --policy "$POLICY" \
  --eval-budget "$EVAL_BUDGET" \
  --solver-num-samples "$SOLVER_SAMPLES" \
  --solver-n-steps "$SOLVER_STEPS" \
  --solver-topk "$SOLVER_TOPK" \
  --num-candidates "$NUM_CANDIDATES"

echo "[trm-decisive] done: $OUT/summary.md"
