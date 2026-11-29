#!/bin/sh
# branch.sh BRANCH: checkout of BRANCH in br/<branch> with its own overlay (gepa main hook, the GEPA team's
# failure_taxonomy, and glitchmap from THIS branch), so every run executes exactly the committed branch.
set -eu
B=$1
XM=/root/glitchmap-xm
D=$XM/br/$(echo "$B" | tr '/' '_')
mkdir -p $XM/br
git -C $XM/glitchmap fetch -q origin
[ -d $D ] || git clone -q $XM/glitchmap $D
git -C $D fetch -q $XM/glitchmap "+refs/remotes/origin/$B:refs/remotes/origin/$B"
git -C $D checkout -q -B "$B" "origin/$B"
rm -rf $D/overlay && mkdir -p $D/overlay
cp -r $XM/overlay/gepa $D/overlay/
cp -r $XM/ext/gnfm/src/failure_taxonomy $D/overlay/
cp -r $D/src/glitchmap $D/overlay/
echo "$B @ $(git -C $D rev-parse --short HEAD)"
