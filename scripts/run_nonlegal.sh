#!/usr/bin/env bash
# Generalisation study: the 70-config grid v2 on non-legal corpora (Qasper, SQuAD-articles), then the
# selection analysis with all three judges (domain-neutral prompt v1g). Uses only GPUs that are free
# (< 2 GB used) when each step starts. Runs unattended. Progress: bash scripts/status.sh
set -u
cd "$(dirname "$0")/.."
RUN=nonlegal_grid_v2; CFG=configs/$RUN.yaml; D=results/$RUN; S=results/study_v1/STATUS_nonlegal
mkdir -p $D/per_query $D/logs /scratch/$USER/retrievalops-serve/logs
# JUDGES_ONLY=1 skips steps 1-2 (grid + no-judge analysis already done) and appends to the status file
if [ "${JUDGES_ONLY:-0}" = 1 ]; then echo "nonlegal judges RESTARTED $(date '+%m-%d %H:%M')" >> $S
else echo "nonlegal STARTED $(date '+%m-%d %H:%M')" > $S; fi
smi() { nvidia-smi "$@" 2>/dev/null || LD_LIBRARY_PATH=$(ls -d /scratch/$USER/nvml-*/lib | tail -1) nvidia-smi "$@"; }
free_gpus() { smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 < 2000 {print $1}' | paste -sd,; }

COMMON="$CFG --run-name $RUN --n-unlabelled 25 50 100 --seeds 0 1 2"
if [ "${JUDGES_ONLY:-0}" != 1 ]; then
# ---- 1. retrieval grid, 20 shards over the free GPUs -----------------------------------------
F=$(free_gpus); [ -n "$F" ] || { echo "FAILED: no free GPU" >> $S; exit 1; }
IFS=, read -ra GPUS <<< "$F"
echo "grid on GPUs $F ($(date +%H:%M))" >> $S
declare -A E=([e5]=e5-large-v2 [qwen3]=Qwen3-Embedding-0.6B [minilm]=all-MiniLM-L6-v2)
SHARDS="128:qwen3 128:e5 2000:qwen3 2000:e5 128:minilm 2000:minilm 128:bm25 2000:bm25 256:qwen3 256:e5 256:minilm 256:bm25 500:qwen3 500:e5 500:minilm 500:bm25 1000:qwen3 1000:e5 1000:minilm 1000:bm25"
i=0; pids=()
for sh in $SHARDS; do
  c=${sh%%:*}; e=${sh##*:}
  if [ "$e" = bm25 ]; then rx="^chunk_size=${c}__retriever=bm25__"
  else rx="^chunk_size=${c}__retriever=(dense|hybrid)__embedding_model=${E[$e]}__"; fi
  CUDA_VISIBLE_DEVICES=${GPUS[$((i % ${#GPUS[@]}))]} .venv/bin/retrievalops run $CFG --match "$rx" --run-name $RUN \
    > $D/logs/shard_${c}_${e}.log 2>&1 &
  pids+=($!); i=$((i + 1))
done
fails=0; for p in "${pids[@]}"; do wait $p || fails=$((fails + 1)); done
n=$(ls $D/per_query/*.jsonl 2>/dev/null | wc -l)
echo "grid finished $(date +%H:%M): $n/70 configs, $fails shard(s) failed" >> $S
{ [ "$fails" -gt 0 ] || [ "$n" -ne 70 ]; } && { echo "FAILED grid - see $D/logs/" >> $S; exit 1; }
.venv/bin/retrievalops summarize $CFG --run-name $RUN > $D/logs/summarize.log 2>&1

# ---- 2. no-judge analysis (oracle, label curves, consensus) at two budgets -------------------
for b in 4000 2000; do
  .venv/bin/python scripts/proxy_study.py $COMMON --budget $b > $D/logs/analysis_${b}c.log 2>&1 \
    || { echo "FAILED analysis ${b}c" >> $S; exit 1; }
done
echo "oracle + consensus done ($(date +%H:%M))" >> $S
fi

# ---- 3. judges, one at a time, each data-parallel over the GPUs free at that moment ----------
judge() {  # tag model_dir served_name port mem
  local tag=$1 dir=$2 name=$3 port=$4 mem=$5 g n up=0
  local ses=judge-${tag//./-}  # tmux does not allow '.' in session names
  g=$(free_gpus); [ -n "$g" ] || { echo "FAILED $tag: no free GPU" >> $S; return 1; }
  n=$(echo "$g" | tr ',' '\n' | wc -l)
  tmux new-session -d -s $ses "bash scripts/serve_judge.sh $dir $name $g $port $mem --data-parallel-size $n --max-num-seqs 64 --limit-mm-per-prompt '{\"image\":0,\"video\":0}' 2>&1 | tee /scratch/$USER/retrievalops-serve/logs/judge-$tag.log"
  for _ in $(seq 120); do curl -s 127.0.0.1:$port/v1/models >/dev/null && { up=1; break; }
    tmux has-session -t $ses 2>/dev/null || break; sleep 10; done
  if [ $up = 1 ]; then
    echo "$tag judging on GPUs $g ($(date +%H:%M))" >> $S
    .venv/bin/python scripts/proxy_study.py $COMMON --budget 4000 --judge-model $name --judge-prompt v1g \
      --judge-url http://127.0.0.1:$port/v1 --judge-tag $tag --judge-concurrency $((64 * n)) > $D/logs/study_$tag.log 2>&1 \
      && echo "$tag done ($(date +%H:%M))" >> $S || echo "FAILED $tag - see $D/logs/study_$tag.log" >> $S
  else
    echo "FAILED to start $tag server - see /scratch/$USER/retrievalops-serve/logs/judge-$tag.log" >> $S
  fi
  tmux kill-session -t $ses 2>/dev/null; sleep 20
}
judge qwen2.5-3b /scratch/$USER/Qwen2.5-3B-Instruct Qwen/Qwen2.5-3B-Instruct 8010 0.25
judge qwen3.5-27b /scratch/$USER/Qwen3.5-27B Qwen/Qwen3.5-27B 8011 0.5
judge gemma-4-31b /scratch/$USER/gemma-4-31B-it google/gemma-4-31B-it 8012 0.6
echo "nonlegal DONE $(date '+%m-%d %H:%M')" >> $S
