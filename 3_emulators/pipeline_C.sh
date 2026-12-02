#!/usr/bin/env bash
# Emulator C (T85 truncated to T31, 6 h step): same CNN, settings and budget as B, one GPU job at a time.
#   train (40 epochs) -> DAgger states from the plain model -> T85 targets (C1_targets.jl) ->
#   _dag fine-tune (10 epochs, lr 5e-4) -> T.1 Jacobians of both models.
# No _aug version (its targets would need the T85 lift for every perturbed state; DAgger alone suffices).
# usage: bash 3_emulators/pipeline_C.sh 0 1 2
set -euo pipefail
cd "$(dirname "$0")/.."
P=${PYTHON:-python}
E=../results/B2_emulators
log() { echo "$(date '+%F %T') $*" | tee -a $E/pipeline_C.log; }
for seed in "$@"; do
  m=C_s${seed}
  log "start $m"
  $P -u 3_emulators/B2_train.py --emulator C --seed $seed > $E/train_$m.log 2>&1
  log "$m: $(tail -n 1 $E/train_$m.log)"
  $P -u 3_emulators/B2_dagger_states.py --model $R/$m >> $E/pipeline_C.log 2>&1
  x=../results/B1_data/dag_C$([ $seed = 0 ] || echo _s$seed)_x.bin
  julia --project=julia 3_emulators/C1_targets.jl $x >> $E/pipeline_C.log 2>&1
  $P 3_emulators/C1_drop_nonfinite.py $x >> $E/pipeline_C.log 2>&1
  $P -u 3_emulators/B2_train.py --emulator C --seed $seed --dagger --init $R/$m --epochs 10 --lr 5e-4 --tag _dag > $E/train_${m}_dag.log 2>&1
  log "$m: $(tail -n 1 $E/train_${m}_dag.log)"
  $P -u 4_experiments/T1_emulators.py $m ${m}_dag >> $E/pipeline_C.log 2>&1
  log "done $m"
done
log "C pipeline finished: seeds $*"
