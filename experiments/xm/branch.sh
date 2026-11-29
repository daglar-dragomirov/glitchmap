#!/bin/sh
# branch.sh BRANCH: fresh checkout of BRANCH in br/<branch> with its own overlay (gepa main hook, the GEPA team's
# failure_taxonomy, and glitchmap from THIS branch), so every run executes exactly the committed branch.
set -eu
B=$1
XM=/root/glitchmap-xm
D=$XM/br/$(echo "$B" | tr '/' '_')
mkdir -p $XM/br
[ -d $D ] || git clone -q $XM/glitchmap $D
git -C $D fetch -q https://github.com/daglar-dragomirov/glitchmap.git "$B:refs/remotes/origin/$B" 2>/dev/null || git -C $XM/glitchmap fetch -q origin
git -C $XM/glitchmap fetch -q origin
git -C $D fetch -q $XM/glitchmap "refs/remotes/origin/$B:refs/remotes/origin/$B"
git -C $D checkout -q -B "$B" "origin/$B"
rm -rf $D/overlay && mkdir -p $D/overlay
cp -r $XM/overlay/gepa $XM/overlay/gepa-*.dist-info $D/overlay/ 2>/dev/null || true
cp -r $XM/ext/gnfm/src/failure_taxonomy $D/overlay/
cp -r $D/src/glitchmap $D/overlay/
echo "$B @ $(git -C $D rev-parse --short HEAD)"
