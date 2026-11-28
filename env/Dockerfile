# One environment for all machines, reproducing the MD PC conda env "nucmd" build-for-build
# (conda-linux-64.lock = `conda list --explicit` from the MD PC, 2026-11-23; python 3.11.18,
# OpenMM 8.6.1 conda-forge b399af47, numpy 2.4.6, pandas 2.3.3, scipy 1.17.1, CUDA 13.5 NVRTC).
#
# Code is NOT baked in: the repo is mounted at /work/repo, so a run is identified by
# (image tag, git commit). Build from the repo root:
#   docker build -t cgnuc-env:$(cat env/VERSION) env
#
# Host requirements: NVIDIA driver supporting CUDA 13.5 or newer (nvidia-smi "CUDA Version" >= 13.5),
# Docker with the NVIDIA container runtime. Pin GPUs per run (--gpus device=N); never "all" on shared PCs.
#
# x3dna (3DNA v2.4) is NOT included: its licence is registration-based and forbids redistribution.
# Each host mounts its own copy read-only at /opt/x3dna (env X3DNA). Only template builds need it
# (OpenABC temp_from_x3dna, stiff_tpl.py); model_flex runs with a CG template do not.
FROM mambaorg/micromamba:2.3.3-debian12-slim

USER root
RUN apt-get update \
 && apt-get install -y --no-install-recommends git procps \
 && rm -rf /var/lib/apt/lists/* \
 && git config --system --add safe.directory '*'
USER $MAMBA_USER

COPY --chown=$MAMBA_USER:$MAMBA_USER conda-linux-64.lock pip-requirements.txt /tmp/env/
RUN micromamba install -y -n base -f /tmp/env/conda-linux-64.lock \
 && micromamba run -n base pip install --no-cache-dir --no-deps -r /tmp/env/pip-requirements.txt \
 && micromamba clean -a -y \
 && micromamba run -n base python -c "import openmm, openabc, pandas; print('openmm', openmm.__version__, openmm.version.git_revision, 'pandas', pandas.__version__)"

ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    X3DNA=/opt/x3dna \
    CG_ROOT=/work/repo \
    CG_DATA=/work/data \
    CG_OUT=/work/out

COPY VERSION /etc/cgnuc-env-version
WORKDIR /work/repo
