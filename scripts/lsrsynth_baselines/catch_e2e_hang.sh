#!/usr/bin/env bash
# Run inside a RESTART job (srun --overlap --jobid=J): abort up to 4 E2E calls that are already
# 48-58 s old (doomed: the limit is 60 s) so faulthandler prints their stack to run_<domain>.log.
end=$((SECONDS + ${1:-600})); n=0
while [ $SECONDS -lt $end ] && [ $n -lt 4 ]; do
    while read -r pid et; do
        tr '\0' '\n' < /proc/$pid/environ | grep -q "^SLURM_JOB_ID=$SLURM_JOB_ID$" || continue
        tr '\0' '\n' < /proc/$pid/environ | grep -q '^PYTHONFAULTHANDLER=1$' || continue
        kill -ABRT "$pid" && echo "aborted $pid at ${et}s" && n=$((n + 1))
    done < <(ps -u "$USER" -o pid=,etimes=,args= | awk '/spawn_main/ && !/resource_tracker/ && $2>=48 && $2<=58 {print $1,$2}')
    sleep 5
done
