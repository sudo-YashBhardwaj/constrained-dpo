#!/usr/bin/env bash
# Run the whole study in order. A step whose output already exists is skipped, so re-run this after a crash.
# Options, as environment variables:
#   SMOKE=1        a quick check: --smoke everywhere, seed 0 only, data in data/smoke/ and runs in runs/smoke/
#   SEEDS="0 1 2"  the seeds to run; the sweep belongs to seed 0
#   PART=all       all, main or sweep
#   TRAIN_ARGS=""  added to every training command, SFT included, e.g. "--batch-size 4 --grad-accum 8"
#   KEEP_MODELS=1  keep each run's model/ folder instead of deleting it once the run is evaluated
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_ENABLE_MPS_FALLBACK=1

SEEDS=${SEEDS:-0 1 2} PART=${PART:-all} TRAIN_ARGS=${TRAIN_ARGS:-}
DATA=data RUNS=runs SMOKE_FLAG=
if [ "${SMOKE:-}" = 1 ]; then
    SEEDS=0 DATA=data/smoke RUNS=runs/smoke SMOKE_FLAG=--smoke
fi
case $PART in all|main|sweep) ;; *) echo "PART must be all, main or sweep, not $PART" >&2; exit 1 ;; esac

# step <output> <command>: run the command unless its output exists
step() {
    if [ -e "$1" ]; then echo "skip: $1 exists"; return; fi
    shift
    echo; echo "== $*"
    "$@"
}

evaluate() {
    step $RUNS/$1/eval.json python -m cdpo.evaluate --run $RUNS/$1 --dev $DATA/ref/pairs_dev_k4.jsonl \
        --test $DATA/test.jsonl $SMOKE_FLAG
}

# run <name> <options>: train, evaluate, and delete the model
run() {
    local name=$1; shift
    if [ -e $RUNS/$name/eval.json ]; then echo "skip: $RUNS/$name is done"; return; fi
    # tokenizer.json is the last file a training script writes, so a half-saved model does not count
    step $RUNS/$name/model/tokenizer.json python -m cdpo.train "$@" --model $RUNS/sft/model \
        --pairs $DATA/ref/pairs_train_k4.jsonl --out $RUNS/$name $SMOKE_FLAG $TRAIN_ARGS
    evaluate $name
    if [ "${KEEP_MODELS:-}" != 1 ]; then rm -r $RUNS/$name/model; fi
}

main_runs() {
    local seed=$1 w
    run dpo_k4_s$seed --method dpo --seed $seed
    for w in 0.1 1 10; do run sft_penalty_k4_w${w}_s$seed --method sft_penalty --w $w --seed $seed; done
    run dpop_k4_s$seed --method dpop --lam-dpop 50 --seed $seed
    run avg_k4_s$seed --method avg --eps 0 --seed $seed
    run cvar_k4_s$seed --method cvar --alpha 0.2 --eps 0 --seed $seed
}

sweep_runs() {
    local eps
    for eps in 0.02 0.05 0.1; do run avg_k4_eps${eps}_s0 --method avg --eps $eps --seed 0; done
}

step $DATA/pairs_dev_k8.jsonl python -m cdpo.data --k 1 2 4 8 $SMOKE_FLAG  # the last file that step writes
step $RUNS/sft/model/tokenizer.json python -m cdpo.sft --out $RUNS/sft $SMOKE_FLAG $TRAIN_ARGS
for split in train dev; do
    step $DATA/ref/pairs_${split}_k4.jsonl python -m cdpo.ref_cache --model $RUNS/sft/model \
        --pairs $DATA/pairs_${split}_k4.jsonl --out $DATA/ref/pairs_${split}_k4.jsonl $SMOKE_FLAG
done
evaluate sft

for seed in $SEEDS; do  # every seed-0 run first, so its results are complete early
    if [ $seed = 0 ] && [ $PART != sweep ]; then main_runs 0; fi
    if [ $seed = 0 ] && [ $PART != main ]; then sweep_runs; fi
done
for seed in $SEEDS; do
    if [ $seed != 0 ] && [ $PART != sweep ]; then main_runs $seed; fi
done
