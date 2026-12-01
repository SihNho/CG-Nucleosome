#!/usr/bin/env bash
# Fetch and build x3dna (3DNA v2.4, BSD 3-Clause) from the pinned submodule ext/x3dna-v2.4, once per host.
# Compiles inside the cgnuc-env image (its conda env has gcc/make), so the host needs only git and Docker.
# The compiled binaries are untracked files in the submodule (ignore = untracked), so the repo stays clean.
# Afterwards scripts/cgrun.sh mounts the submodule at /opt/x3dna when X3DNA_HOST and host /opt/x3dna are absent.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
TAG="cgnuc-env:$(tr -d '[:space:]' < "$REPO/env/VERSION")"
git -C "$REPO" submodule update --init ext/x3dna-v2.4
X=$REPO/ext/x3dna-v2.4
echo "x3dna submodule at $(git -C "$X" rev-parse HEAD)"
docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$X:/x3dna" "$TAG" bash -c "cd /x3dna/src && make"
for b in rebuild find_pair analyze fiber; do [[ -x $X/bin/$b ]] || { echo "missing $X/bin/$b"; exit 1; }; done
echo "built: $X/bin (mounted by scripts/cgrun.sh at /opt/x3dna)"
