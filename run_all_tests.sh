#!/usr/bin/env bash
# Run the report's experiments, then print a summary table (test mean +- std over seeds).
#
#   bash run_all_tests.sh            # main comparison + ablation
#   bash run_all_tests.sh main       # RNN, PyHealth Transformer, BEHRT on mortality and extended stay
#   bash run_all_tests.sh ablation   # BEHRT vs BEHRT without attention, mortality only
#   DRY_RUN=1 bash run_all_tests.sh  # only print the commands
#
# Seeds 42, 43, 44 everywhere. Results, checkpoints and logs go to $OUT (default ./output/final).
# A run whose result file already exists is skipped, so an interrupted run can be resumed, and the
# BEHRT mortality runs shared by the main comparison and the ablation are trained only once.
# Delete $OUT (or set OUT=...) to start from scratch.

set -u
cd "$(dirname "$0")"

MODE="${1:-all}"
case "$MODE" in all|main|ablation) ;; *) echo "usage: bash $0 [all|main|ablation]"; exit 2 ;; esac

if   [ -x .venv/Scripts/python.exe ]; then PY=.venv/Scripts/python.exe   # Windows venv
elif [ -x .venv/bin/python ];         then PY=.venv/bin/python           # Linux / macOS venv
else PY=python; fi

OUT="${OUT:-./output/final}"
LOGS="$OUT/logs"
SEEDS="42 43 44"
mkdir -p "$LOGS"
FAILED=()

# BEHRT settings chosen by validation AUROC in the tuning sweep
behrt_args() {  # $1 = task
    if [ "$1" = mortality ]; then echo "--lr 3e-4 --behrt_layers 3 --behrt_dropout 0.2"
    else                          echo "--lr 3e-4 --behrt_layers 3 --behrt_dropout 0.4"; fi
}

# run NAME TASK SEED ARGS... ; NAME is the result-file name (model, plus _tag if a tag is given)
run() {
    local name=$1 task=$2 seed=$3; shift 3
    local result="$OUT/result_${task}_${name}_seed${seed}.json"
    local log="$LOGS/${task}_${name}_seed${seed}.log"
    local cmd=("$PY" baseline_synthetic_mimic3_rnn.py --task "$task" --seed "$seed" --output "$OUT" "$@")
    if [ -f "$result" ]; then echo "skip   $task $name seed $seed (result exists)"; return; fi
    if [ -n "${DRY_RUN:-}" ]; then echo "${cmd[*]}"; return; fi
    echo "[$(date +%H:%M:%S)] run    $task $name seed $seed  (log: $log)"
    if ! "${cmd[@]}" > "$log" 2>&1; then
        echo "           FAILED, see $log"; FAILED+=("$task $name seed $seed")
    elif ! grep -q "Device: cuda" "$log"; then
        echo "           note: ran on CPU, not GPU"
    fi
}

if [ "$MODE" != ablation ]; then
    echo "== Main comparison: RNN, PyHealth Transformer, BEHRT; mortality and extended stay =="
    for task in mortality los; do
        for seed in $SEEDS; do
            run rnn          "$task" "$seed" --model rnn
            run transformer  "$task" "$seed" --model transformer
            run behrt_tuned  "$task" "$seed" --model behrt --tag tuned $(behrt_args "$task")
        done
    done
fi

if [ "$MODE" != main ]; then
    echo "== Ablation: BEHRT vs BEHRT without attention (mean of code embeddings); mortality =="
    for seed in $SEEDS; do
        run behrt_tuned  mortality "$seed" --model behrt --tag tuned  $(behrt_args mortality)
        run behrt_noattn mortality "$seed" --model behrt --tag noattn --lr 3e-4 --behrt_layers 0 --behrt_dropout 0.2
    done
fi

[ -n "${DRY_RUN:-}" ] && exit 0

echo
echo "== Summary: test set, mean +- std over seeds =="
"$PY" - "$OUT" <<'EOF'
import glob, json, os, sys
from collections import defaultdict
import numpy as np
out = sys.argv[1]
groups = defaultdict(list)
for f in glob.glob(os.path.join(out, "result_*_seed*.json")):
    r = json.load(open(f))
    name = r["model"] + ("_" + r["tag"] if r.get("tag") else "")
    groups[(r["task"], name)].append(r)
order = ["rnn", "transformer", "behrt_tuned", "behrt_noattn"]
print(f"{'task':10s} {'model':14s} {'n':>2s}  {'AUROC':>15s}  {'AUPRC':>15s}  {'sec/run':>7s}")
for (task, name), rs in sorted(groups.items(), key=lambda kv: (kv[0][0] != "mortality", order.index(kv[0][1]) if kv[0][1] in order else 99)):
    def ms(k):
        v = np.array([r[k] for r in rs])
        return f"{v.mean():.4f}+-{v.std(ddof=1) if len(v) > 1 else 0:.4f}"
    sec = np.mean([r["train_seconds"] for r in rs])
    print(f"{task:10s} {name:14s} {len(rs):2d}  {ms('test_auroc'):>15s}  {ms('test_auprc'):>15s}  {sec:7.0f}")
EOF

if [ ${#FAILED[@]} -gt 0 ]; then
    echo; echo "FAILED runs:"; printf '  %s\n' "${FAILED[@]}"; exit 1
fi
