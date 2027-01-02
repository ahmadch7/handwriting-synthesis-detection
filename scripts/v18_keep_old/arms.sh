#!/bin/bash
# arms.sh LINES ARM_SEED ... : four at a time, one core each; what is there is not trained again
H=$(cd $(dirname $0) && pwd); cd $KEEP_OLD; L=$1; shift; export OMP_NUM_THREADS=1
printf '%s\n' "$@" | xargs -P 4 -I{} sh -c 'n={}; [ -f models/$n.pt ] || python3 -W ignore '$H'/train.py ${n%_*} ${n##*_} '$L' 1 >> arms.log 2>&1; [ -f scores/$n.npz ] || T=1 python3 -W ignore '$H'/judge.py $n >> arms.log 2>&1'
echo "done $*" >> arms.log
