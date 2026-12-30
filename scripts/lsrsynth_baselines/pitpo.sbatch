#!/usr/bin/env bash
#SBATCH --job-name=lsr-pitpo
#SBATCH --gres=gpu:1
#SBATCH --constraint=a6000|6000ada|l40s|h100
#SBATCH --exclude=bhattacharjee-compute-02
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --requeue
# usage: sbatch --array=0-N pitpo.sbatch OUT_DIR domain:P1 domain:P2 ...
# Each task first runs a 20-candidate smoke test. Upstream does no training for the first 200
# candidates, so online training is checked at the end of the real run instead.
set -uo pipefail
REPO=/home/sca63/meta_sr; W=$REPO/data/baseline_weights; HERE=$REPO/scripts/lsrsynth_baselines
OUT=$(realpath -m "$1"); shift
# a single @FILE argument lists one domain:problem per line; HOURS caps search time and skips the smoke test
[[ $1 == @* ]] && mapfile -t specs < "${1#@}" || specs=("$@")
spec=${specs[$SLURM_ARRAY_TASK_ID]}; dom=${spec%%:*}; prob=${spec#*:}
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 WANDB_MODE=disabled VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 UNSLOTH_DISABLE_STATISTICS=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
R=$OUT/$prob; mkdir -p "$R"
[ -f "$R/DONE" ] && { echo "already done"; exit 0; }
echo "node $(hostname) gpu ${CUDA_VISIBLE_DEVICES:-} job $SLURM_JOB_ID $prob $(date)"; nvidia-smi -L
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 30 > "$R/gpu_$SLURM_JOB_ID.csv" &
trap 'kill $(jobs -p) 2>/dev/null' EXIT
run() { ~/.conda/envs/pitpo/bin/python "$HERE/pitpo_run.py" "$1" --domain "$dom" --problem "$prob" \
        --model "$W/hf/Meta-Llama-3.1-8B-Instruct" --gpu "${CUDA_VISIBLE_DEVICES:-0}" --max-samples "$2" ${HOURS:+--hours $HOURS}; }
if [ -z "${HOURS:-}" ] && [ ! -f "$R/SMOKE_OK" ]; then
    S=$OUT/smoke/${prob}_$SLURM_JOB_ID; mkdir -p "$S"
    (run "$S" 20) > "$S/train.out" 2>&1
    valid=$(grep -c '"score": -' "$S/candidates/$prob.jsonl")
    echo "smoke: valid=$valid $(date)"
    [ "${valid:-0}" -ge 5 ] || { echo "SMOKE FAILED"; tail -60 "$S/train.out"; exit 1; }
    touch "$R/SMOKE_OK"
fi
(run "$R" 2500) > "$R/train_$SLURM_JOB_ID.out" 2>&1; rc=$?
echo "finished rc=$rc trainings=$(grep -c "GRPO training done" "$R/train_$SLURM_JOB_ID.out") candidates=$(wc -l < "$R/candidates/$prob.jsonl") $(date)"; exit $rc
