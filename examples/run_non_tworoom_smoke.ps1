$ErrorActionPreference = "Stop"

Set-Location (Join-Path $PSScriptRoot "..")

python scripts/analysis/run_visual_fourrooms_trm_benchmark.py `
  --output-dir outputs/smoke_non_tworoom `
  --maze-kind alternating_rooms `
  --grid-size 15 `
  --train-seeds 11 `
  --eval-episodes 6 `
  --train-trajectories 80 `
  --train-pairs 512 `
  --val-pairs 128 `
  --epochs 1 `
  --batch-size 128 `
  --horizon 8 `
  --max-steps 35 `
  --num-samples 32 `
  --cem-iters 2 `
  --topk 8 `
  --route-candidates 4 `
  --scsa-candidates 32 `
  --device cpu
