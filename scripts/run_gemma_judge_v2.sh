#!/usr/bin/env bash
# Second judge family: Gemma-4-31B on the 70-config grid v2 (prompt v1, graded + strict scoring,
# recall@4000c, n in {25,50,100}, seeds 0-2). Merges into results/lbr_full_grid_v2/analysis.
# Gemma is replicated over GPUs 1-3 (vLLM data parallel); GPU 0 stays free. Stops the server at the end.
# Progress: bash scripts/status.sh
set -u
cd "$(dirname "$0")/.."
S=results/study_v1/STATUS_gemma_v2; L=results/study_v2; mkdir -p $L /scratch/$USER/retrievalops-serve/logs
GPUS=${GPUS:-1,2,3}; NGPU=$(echo $GPUS | tr ',' '\n' | wc -l)
echo "gemma judge STARTED $(date +%H:%M) on GPUs $GPUS" > $S
tmux new-session -d -s judge-gemma31b "bash scripts/serve_judge.sh /scratch/$USER/gemma-4-31B-it google/gemma-4-31B-it $GPUS 8012 0.6 --data-parallel-size $NGPU --max-num-seqs 64 --limit-mm-per-prompt '{\"image\":0,\"video\":0}' 2>&1 | tee /scratch/$USER/retrievalops-serve/logs/judge-gemma31b.log"
up=0
for _ in $(seq 120); do curl -s 127.0.0.1:8012/v1/models >/dev/null && { up=1; break; }
  tmux has-session -t judge-gemma31b 2>/dev/null || break; sleep 10; done
[ $up = 1 ] || { echo "FAILED to start Gemma server - see /scratch/$USER/retrievalops-serve/logs/judge-gemma31b.log" >> $S; tmux kill-session -t judge-gemma31b 2>/dev/null; exit 1; }
echo "server up, judging ($(date +%H:%M))" >> $S
.venv/bin/python scripts/proxy_study.py configs/lbr_full_grid_v2.yaml --run-name lbr_full_grid_v2 --budget 4000 \
  --n-unlabelled 25 50 100 --seeds 0 1 2 --judge-model google/gemma-4-31B-it --judge-url http://127.0.0.1:8012/v1 \
  --judge-tag gemma-4-31b --judge-concurrency $((64 * NGPU)) > $L/study_gemma.log 2>&1 \
  && echo "gemma judge DONE $(date +%H:%M) (server stopped)" >> $S \
  || echo "FAILED gemma study - see $L/study_gemma.log" >> $S
tmux kill-session -t judge-gemma31b 2>/dev/null
