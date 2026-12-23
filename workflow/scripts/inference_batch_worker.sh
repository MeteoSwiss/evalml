#!/bin/bash
# Slurm side of evalml.inference_batch: runs the queued per-init scripts one after another on this node, so that only
# the first init pays for the cold file cache. A failed init is recorded and the next one still runs.
#   inference_batch_worker.sh SESSION_DIR INITS_PER_JOB IDLE_S LIMIT_S RESERVE_S
# Ends when the submitter removes SESSION_DIR/open, after INITS_PER_JOB inits, after IDLE_S without work, or when less than RESERVE_S of the time limit is left.
set -u
session=$1 max=$2 idle=$3 limit=$4 reserve=$5
q=$session/queue
n=0 idle_since=$SECONDS why="inits per job reached"
echo "[$(date)] worker on $(hostname), job ${SLURM_JOB_ID:-none}: up to $max inits, ${limit}s limit"
while ((n < max)); do
    if [ ! -e "$session/open" ]; then why="told to end" && break; fi
    if ((n > 0 && limit - SECONDS < reserve)); then why="less than ${reserve}s left" && break; fi
    item=$(find "$q" -name '*.sh' | sort | head -n 1)
    if [ -z "$item" ]; then
        if ((SECONDS - idle_since >= idle)); then why="idle for ${idle}s" && break; fi
        sleep 2
        continue
    fi
    id=$(basename "$item" .sh)
    # atomic claim: the submitter takes an item back with the same kind of rename, only one of the two succeeds
    mv "$item" "$q/$id.running" 2>/dev/null || continue
    n=$((n + 1))
    t0=$(date +%s)
    echo "[$(date)] init $id: start ($n of up to $max)"
    bash "$q/$id.running"
    rc=$?
    t1=$(date +%s)
    echo "[$(date)] init $id: rc $rc after $((t1 - t0))s"
    echo "$rc $t0 $t1 $n $(hostname)" >"$q/$id.rc.tmp" && mv "$q/$id.rc.tmp" "$q/$id.rc"
    idle_since=$SECONDS
done
touch "$session/closed" && rm -f "$session/open"
echo "[$(date)] worker ends: $why, $n inits run"
