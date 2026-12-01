# Run a command inside the pinned environment image on ONE chosen GPU (Windows + Docker Desktop/WSL2).
#   scripts\cgrun.ps1 -Gpu 0 -Out C:\Users\me\cg_out [-Data D:\cg_data] [-Dirty] -- python model_flex/pull_mono.py ...
# Same mounts and rules as cgrun.sh: repo at /work/repo, data read-only at /work/data, outputs at /work/out,
# x3dna read-only at /opt/x3dna from $env:X3DNA_HOST if set, else the built submodule ext/x3dna-v2.4. Refuses uncommitted changes unless -Dirty.
param(
  [Parameter(Mandatory = $true)][string]$Gpu,
  [Parameter(Mandatory = $true)][string]$Out,
  [string]$Data = "",
  [switch]$Dirty,
  [Parameter(ValueFromRemainingArguments = $true)][string[]]$Cmd
)
$ErrorActionPreference = "Stop"
$Repo = (Resolve-Path "$PSScriptRoot\..").Path
$Tag = "cgnuc-env:" + (Get-Content "$Repo\env\VERSION" -Raw).Trim()
$Commit = (git -C $Repo rev-parse HEAD).Trim()
if (git -C $Repo status --porcelain) {
  if ($Dirty) { $Commit = "$Commit-dirty" } else { throw "uncommitted changes in $Repo; commit first or pass -Dirty" }
}
if ($Cmd.Count -gt 0 -and $Cmd[0] -eq "--") { $Cmd = $Cmd[1..($Cmd.Count - 1)] }
New-Item -ItemType Directory -Force $Out | Out-Null
$a = @("run", "--rm", "--gpus", "device=$Gpu",
       "-v", "${Repo}:/work/repo", "-v", "${Out}:/work/out",
       "-e", "CG_COMMIT=$Commit", "-e", "CG_IMAGE=$Tag", "-e", "CG_HOST=$env:COMPUTERNAME", "-e", "CG_GPU_INDEX=$Gpu")
# Docker Desktop runs on WSL2, which exposes every GPU through /dev/dxg whatever --gpus says, so pin the GPU with
# CUDA_VISIBLE_DEVICES (PCI bus order = nvidia-smi index). The chosen GPU is device 0 inside: pass --device 0.
$a += @("-e", "CUDA_DEVICE_ORDER=PCI_BUS_ID", "-e", "CUDA_VISIBLE_DEVICES=$Gpu")
if ($Data) { $a += @("-v", "${Data}:/work/data:ro") }
$X3 = ""
if ($env:X3DNA_HOST) { $X3 = $env:X3DNA_HOST }
elseif (Test-Path "$Repo\ext\x3dna-v2.4\bin\rebuild") { $X3 = "$Repo\ext\x3dna-v2.4" }   # submodule, built by scripts/build_x3dna.sh
if ($X3 -and (Test-Path $X3)) { $a += @("-v", "${X3}:/opt/x3dna:ro", "-e", "CG_X3DNA_SRC=$X3") }
$a += @($Tag) + $Cmd   # the image entrypoint activates the base env
& docker @a
exit $LASTEXITCODE
