#!/usr/bin/env bash
# Full emulator pipeline per seed, run strictly one GPU job at a time:
#   train (40 epochs) -> _aug fine-tune (15 epochs, lr 5e-4) -> DAgger states -> true targets ->
#   _dag fine-tune (10 epochs, lr 5e-4) -> T.1 Jacobians (log det, A_l) of all three models.
# Same settings as seed 0. Logs to results/B2_emulators/train_<emu>_s<seed>[_aug|_dag].log and
# results/B2_emulators/pipeline.log.
#
# usage: bash 3_emulators/pipeline_0B.sh 1 2
set -euo pipefail
cd "$(dirname "$0")/.."
P=${PYTHON:-python}
E=../results/B2_emulators
log() { echo "$(date '+%F %T') $*" | tee -a $E/pipeline.log; }

for seed in "$@"; do
  for emu in 0 B; do
    period=$([ $emu = 0 ] && echo 2400 || echo 21600)
    m=${emu}_s${seed}
    log "start $m"
    $P -u 3_emulators/B2_train.py --emulator $emu --seed $seed > $E/train_$m.log 2>&1
    $P -u 3_emulators/B2_train.py --emulator $emu --seed $seed --aug --init $R/$m --epochs 15 --lr 5e-4 --tag _aug > $E/train_${m}_aug.log 2>&1
    log "$m: $(tail -n 1 $E/train_${m}_aug.log)"
    $P -u 3_emulators/B2_dagger_states.py --model $R/${m}_aug >> $E/pipeline.log 2>&1
    x=../results/B1_data/dag_${emu}$([ $seed = 0 ] || echo _s$seed)_x.bin   # seed 0 has no suffix (B2_dagger_states.py)
    julia --project=julia 3_emulators/B1_targets.jl $x $period >> $E/pipeline.log 2>&1
    $P -u 3_emulators/B2_train.py --emulator $emu --seed $seed --aug --dagger --init $R/${m}_aug --epochs 10 --lr 5e-4 --tag _dag > $E/train_${m}_dag.log 2>&1
    log "$m: $(tail -n 1 $E/train_${m}_dag.log)"
    $P -u 4_experiments/T1_emulators.py $m ${m}_aug ${m}_dag >> $E/pipeline.log 2>&1
    log "done $m"
  done
done
log "pipeline finished: seeds $*"
