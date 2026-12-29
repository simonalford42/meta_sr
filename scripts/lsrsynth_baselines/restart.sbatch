#!/usr/bin/env bash
#SBATCH --job-name=lsr-restart
#SBATCH --gres=gpu:1
#SBATCH --constraint=a6000|6000ada|l40s|h100
#SBATCH --exclude=bhattacharjee-compute-02
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=36:00:00
#SBATCH --requeue
# usage: sbatch restart.sbatch OUT_DIR domain:P1,P2 [domain:P3 ...]
# One GPU serves Qwen3-8B (vLLM) and runs RESTART's E2E model. A 20-candidate smoke test gates the run.
set -uo pipefail
REPO=/home/sca63/meta_sr; W=$REPO/data/baseline_weights; HERE=$REPO/scripts/lsrsynth_baselines
OUT=$(realpath -m "$1"); shift
# as an array, a single @FILE argument lists one shard of domain:P1,P2 specs per line
if [[ $1 == @* ]]; then
    read -ra specs < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${1#@}"); set -- "${specs[@]}"
    OUT=$OUT/shard_$(printf %02d "$SLURM_ARRAY_TASK_ID")
fi
mkdir -p "$OUT"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 WANDB_MODE=disabled VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
echo "node $(hostname) gpu ${CUDA_VISIBLE_DEVICES:-} job $SLURM_JOB_ID $(date)"; nvidia-smi -L

# E2E weights on node-local disk (its 60 s limit includes loading them)
LOCAL=/tmp/${USER}_restart_e2e; mkdir -p "$LOCAL"
cmp -s "$W/e2e/model1.pt" "$LOCAL/e2e.pt" || { cp "$W/e2e/model1.pt" "$LOCAL/e2e.pt.$SLURM_JOB_ID" && mv "$LOCAL/e2e.pt.$SLURM_JOB_ID" "$LOCAL/e2e.pt"; }
ln -sfn "$LOCAL/e2e.pt" "$OUT/e2e.pt"

PORT=$((20000 + SLURM_JOB_ID % 20000))
~/.conda/envs/vllm_serve/bin/vllm serve "$W/hf/Qwen3-8B" --served-model-name Qwen/Qwen3-8B --dtype auto \
    --api-key token-abc123 --host 127.0.0.1 --port $PORT --gpu-memory-utilization 0.5 --seed "${SEED:-0}" \
    > "$OUT/vllm_$SLURM_JOB_ID.log" 2>&1 &
VLLM=$!
trap 'kill $(jobs -p) 2>/dev/null' EXIT
until curl -sf -H "Authorization: Bearer token-abc123" http://127.0.0.1:$PORT/v1/models > /dev/null; do
    kill -0 $VLLM 2>/dev/null || { echo "vLLM died"; tail -40 "$OUT/vllm_$SLURM_JOB_ID.log"; exit 1; }
    sleep 5
done
echo "vLLM ready $(date)"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 30 > "$OUT/gpu_$SLURM_JOB_ID.csv" &

PY=~/.conda/envs/restart/bin/python
cd "$OUT"
if [ ! -f "$OUT/SMOKE_OK" ]; then
    SMOKE=$OUT/smoke_$SLURM_JOB_ID; mkdir -p "$SMOKE"; ln -sfn "$LOCAL/e2e.pt" "$SMOKE/e2e.pt"
    (cd "$SMOKE" && timeout 40m $PY "$HERE/restart_run.py" "$SMOKE" --dataset bio_pop_growth --problems BPG10 \
        --port $PORT --max-samples 20 > smoke.log 2>&1)
    valid=$(grep -c '"score": -' "$SMOKE/candidates/BPG10.jsonl"); e2e=$(grep -c '"ok": true' "$SMOKE/e2e_BPG10.jsonl")
    echo "smoke: valid=$valid e2e_ok=$e2e $(date)"
    [ "${valid:-0}" -ge 5 ] && [ "${e2e:-0}" -ge 5 ] && [ -s "$SMOKE/results.jsonl" ] || { echo "SMOKE FAILED"; tail -40 "$SMOKE/smoke.log"; exit 1; }
    touch "$OUT/SMOKE_OK"
fi

pids=()
for spec in "$@"; do
    dom=${spec%%:*}; probs=${spec#*:}; n=$(tr ',' '\n' <<< "$probs" | wc -l)
    $PY "$HERE/restart_run.py" "$OUT" --dataset "$dom" --problems "$probs" --port $PORT --workers "$n" \
        --e2e-slots "${E2E_SLOTS:-8}" > "$OUT/run_$dom.log" 2>&1 &
    pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
echo "finished rc=$rc, $(wc -l < "$OUT/results.jsonl") problems done $(date)"
exit $rc
