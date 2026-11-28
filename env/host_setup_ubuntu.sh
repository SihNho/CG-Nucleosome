#!/bin/bash
# One-time host setup for Ubuntu (native or WSL2): Docker Engine + NVIDIA Container Toolkit.
#   sudo bash env/host_setup_ubuntu.sh [user]        (user is added to the docker group; default $SUDO_USER)
# The same script is used on every machine so that all hosts run the same Linux Docker Engine.
# It does NOT install an NVIDIA driver:
#   - WSL2: the Windows driver provides the GPU (/usr/lib/wsl/lib). Never install a Linux driver inside WSL.
#   - native Ubuntu: install a driver with CUDA >= 13.5 first (ubuntu-drivers / NVIDIA .run), then run this.
# Safe to re-run. Touches only apt sources, docker/nvidia packages, /etc/docker/daemon.json and the docker group.
set -euo pipefail
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
U=${1:-${SUDO_USER:-}}
WSL=0; grep -qi microsoft /proc/version && WSL=1
echo "host: $(. /etc/os-release; echo $PRETTY_NAME)  wsl=$WSL  user=${U:-none}"

if [ "$WSL" = 1 ] && ! ps -p 1 -o comm= | grep -q systemd; then
  echo "systemd is not PID 1. Add to /etc/wsl.conf:  [boot]  systemd=true  then 'wsl --shutdown' and re-run."; exit 1
fi

apt-get update -q
apt-get install -y -q ca-certificates curl gnupg

# Docker Engine (docker.com apt repository)
install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
chmod a+r /etc/apt/keyrings/docker.asc
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $(. /etc/os-release; echo $VERSION_CODENAME) stable" \
  > /etc/apt/sources.list.d/docker.list

# NVIDIA Container Toolkit (nvidia.github.io apt repository)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | gpg --batch --yes --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  > /etc/apt/sources.list.d/nvidia-container-toolkit.list

apt-get update -q
apt-get install -y -q docker-ce docker-ce-cli containerd.io docker-buildx-plugin nvidia-container-toolkit
nvidia-ctk runtime configure --runtime=docker
systemctl enable --now docker
systemctl restart docker
[ -n "$U" ] && usermod -aG docker "$U" && echo "added $U to group docker (log out/in or 'newgrp docker')"

echo "--- versions"
docker version --format 'docker {{.Server.Version}}'
nvidia-ctk --version | head -1
echo "--- GPU check on device ${CHECK_GPU:-0} only (pulls a small CUDA base image; never all GPUs on shared PCs)"
docker run --rm --gpus "device=${CHECK_GPU:-0}" nvidia/cuda:12.6.3-base-ubuntu24.04 nvidia-smi --query-gpu=index,name,driver_version --format=csv
