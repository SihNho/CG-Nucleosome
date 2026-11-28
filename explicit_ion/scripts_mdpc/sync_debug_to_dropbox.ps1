# Copy the small files needed to debug a run (logs, setup/progress/provenance json, PC environment records)
# from WSL to Dropbox every 10 min, for every run including unfinished, failed or stalled ones.
# Goes to a separate tree (explicit_ion\run_logs) so analysis folders keep holding finished windows only.
# Files larger than 5 MB are skipped. Nothing is deleted on either side.
#   powershell -File sync_debug_to_dropbox.ps1          one pass
#   powershell -File sync_debug_to_dropbox.ps1 -Loop    repeat every 10 min
param([switch]$Loop)
$distro = ((wsl -l -q) -replace "`0", "" | Where-Object { $_.Trim() } | Select-Object -First 1).Trim()
$src = "\\wsl.localhost\$distro\home\cw\md_nucleosome_WT\explicit_ion"
$dst = "D:\Sihyeong\Dropbox\MD nucleosome WT\explicit_ion"
$log = "D:\Sihyeong\MD\nucleosome WT\explicit_ion\sync_to_dropbox.log"
function Pass {
  foreach ($sub in "stage2", "array2", "array", "stage1", "stiffness_1123") {
    if (-not (Test-Path "$src\$sub")) { continue }
    robocopy "$src\$sub" "$dst\run_logs\$sub" *.log *.out *.err setup.json progress.json provenance.json /S /MAX:5000000 /XD inputs __pycache__ /R:1 /W:2 /NFL /NDL /NJH /NJS /NP | Out-Null
    if ($LASTEXITCODE -ge 8) { Add-Content $log "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') FAILED run_logs\$sub robocopy code $LASTEXITCODE" -Encoding utf8 }
  }
  if (Test-Path "$src\machines") { robocopy "$src\machines" "$dst\machines" /E /R:1 /W:2 /NFL /NDL /NJH /NJS /NP | Out-Null }
}
if ($Loop) { while ($true) { Pass; Start-Sleep -Seconds 600 } } else { Pass; "done" }
