#!/bin/bash
# Queue runner for a variant tree: launches the seed-0 runs (gepa, adamast, glitchmap) x (hotpot, hover, ifbench) from
# the variant's branches, at most MAXRUN at a time, an enriched arm only once its taxonomy exists. Budget = the RIDER
# anchor's max_metric_calls (xm.py default), DEV300, THREADS threads. A run whose directory exists without a
# result.json is reported once and not relaunched (a failed run is never silently retried).
# env: XM_ROOT XM_PROXY XM_STRONG  PREFIX (unit prefix, e.g. L)  BR (branch prefix, e.g. exp/luna-)  MAXRUN  THREADS
#      ARMS (default "gepa adamast glitchmap"; the branch of arm A is $BR$A)
set -u
INFRA=/root/glitchmap-xm
L="sh $INFRA/glitchmap/experiments/xm/launch.sh"
MAXRUN=${MAXRUN:-3}; THREADS=${THREADS:-7}; ARMS=${ARMS:-"gepa adamast glitchmap"}
export XM_ROOT XM_PROXY XM_STRONG
running() { systemctl list-units "glitchmap-xm-$PREFIX-r-*" --state=active --no-legend | wc -l; }
declare -A told
while true; do
  [ -f "$XM_ROOT/STOP" ] && { echo "$(date +%T) STOP"; exit 0; }
  open=0
  for a in $ARMS; do for d in hotpot hover ifbench; do
    u=$PREFIX-r-$d-$a
    [ -f "$XM_ROOT/runs/$d/$a-s0/result.json" ] && continue
    if systemctl is-active --quiet "glitchmap-xm-$u"; then open=$((open+1)); continue; fi
    if [ -d "$XM_ROOT/runs/$d/$a-s0" ]; then
      [ -z "${told[$u]:-}" ] && { echo "$(date +%T) $u: no result.json and not running (failed), left alone"; told[$u]=1; }
      continue
    fi
    open=$((open+1))
    case $a in
      adamast) [ -f "$XM_ROOT/tax/$d/adamast/taxonomy.json" ] || continue ;;
      glitchmap*) [ -f "$XM_ROOT/tax/$d/glitchmap-taxonomy.json" ] || continue ;;
    esac
    [ "$(running)" -ge "$MAXRUN" ] && continue
    systemctl reset-failed "glitchmap-xm-$u" 2>/dev/null
    $L "$BR$a" "$u" run --ds $d --arm $a --seed 0 --threads "$THREADS" && echo "$(date +%T) launched $u"
    sleep 5
  done; done
  [ $open -eq 0 ] && { echo "$(date +%T) nothing left to launch or wait for"; exit 0; }
  sleep 60
done
