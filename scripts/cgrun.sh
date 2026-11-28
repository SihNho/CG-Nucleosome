#!/usr/bin/env bash
# Run a command inside the pinned environment image on ONE chosen GPU (Linux / WSL2 hosts).
#   scripts/cgrun.sh --gpu 0 --data /path/to/data --out /path/to/out -- python model_flex/pull_mono.py ...
# The repo (this checkout) is mounted at /work/repo, data at /work/data (read-only), outputs at /work/out.
# x3dna is mounted read-only from $X3DNA_HOST (default /opt/x3dna) when that folder exists.
# Refuses to run with uncommitted changes unless --dirty is given, so every result maps to a commit.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
GPU=""; DATA=""; OUT=""; DIRTY=0
while [[ $# -gt 0 ]]; do
  case $1 in
    --gpu) GPU=$2; shift 2;;
    --data) DATA=$2; shift 2;;
    --out) OUT=$2; shift 2;;
    --dirty) DIRTY=1; shift;;
    --) shift; break;;
    *) echo "unknown option $1"; exit 2;;
  esac
done
[[ -n $GPU ]] || { echo "--gpu N is required (never all GPUs on shared PCs)"; exit 2; }
[[ -n $OUT ]] || { echo "--out DIR is required"; exit 2; }
TAG="cgnuc-env:$(tr -d '[:space:]' < "$REPO/env/VERSION")"
COMMIT=$(git -C "$REPO" rev-parse HEAD)
if [[ -n $(git -C "$REPO" status --porcelain) ]]; then
  if [[ $DIRTY == 1 ]]; then COMMIT="$COMMIT-dirty"; else
    echo "uncommitted changes in $REPO; commit first or pass --dirty"; exit 3; fi
fi
mkdir -p "$OUT"
# Run as the host user so outputs are owned by them. That uid has no home in the image, so HOME=/tmp, and the
# command goes through the image entrypoint (activates base) instead of `micromamba run`, which needs mambauser's home.
ARGS=(--rm --gpus "device=$GPU" -u "$(id -u):$(id -g)" -e HOME=/tmp
      -v "$REPO:/work/repo" -v "$OUT:/work/out"
      -e CG_COMMIT="$COMMIT" -e CG_IMAGE="$TAG" -e CG_HOST="$(hostname)" -e CG_GPU_INDEX="$GPU")
[[ -n $DATA ]] && ARGS+=(-v "$DATA:/work/data:ro")
X3=${X3DNA_HOST:-/opt/x3dna}; [[ -d $X3 ]] && ARGS+=(-v "$X3:/opt/x3dna:ro")
exec docker run "${ARGS[@]}" "$TAG" "$@"
