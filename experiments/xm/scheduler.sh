#!/bin/bash
# Queue runner: launches the remaining (dataset, arm, seed) runs, at most MAXRUN at a time, only when the projected
# spend stays under SOFT_CAP (the proxy's hard cap stops everything anyway), and only once a run's taxonomy exists.
# Usage: scheduler.sh "SEEDS" MAXRUN EST_USD_PER_RUN SOFT_CAP_USD
XM=/root/glitchmap-xm
SEEDS=${1:-"0 1 2"}; MAXRUN=${2:-9}; EST=${3:-0.9}; SOFT=${4:-28}
L="sh $XM/glitchmap/experiments/xm/launch.sh"
running() { systemctl list-units 'glitchmap-xm-r-*' --state=active --no-legend | wc -l; }
spent() { python3 -c "import json;print(json.load(open('$XM/proxy-state.json'))['spent_usd'])"; }
while true; do
  [ -f $XM/STOP ] && { echo "STOP"; exit 0; }
  pending=0
  for s in $SEEDS; do for d in hotpot hover ifbench; do for a in gepa glitchmap adamast; do
    u=r-$d-$a-s$s
    [ -d $XM/runs/$d/$a-s$s ] && continue
    pending=$((pending+1))
    systemctl is-active --quiet glitchmap-xm-$u && continue
    [ $a = adamast ] && [ ! -f $XM/tax/$d/adamast/taxonomy.json ] && continue
    [ $(running) -ge $MAXRUN ] && continue
    ok=$(python3 -c "print(int($(spent) + $EST * ($(running) + 1) <= $SOFT))")
    [ "$ok" = 1 ] || { echo "$(date +%T) budget: not launching $u"; continue; }
    systemctl reset-failed glitchmap-xm-$u 2>/dev/null
    $L $u run --ds $d --arm $a --seed $s --budget 1500 --n-dev 300 --threads 4 && echo "$(date +%T) launched $u"
    sleep 5
  done; done; done
  [ $pending -eq 0 ] && { echo "$(date +%T) all done"; exit 0; }
  sleep 60
done
