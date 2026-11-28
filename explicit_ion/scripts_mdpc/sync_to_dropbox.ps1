# Copy finished umbrella windows from WSL to the Dropbox folder. Only windows whose progress.json
# shows the end of a round (4, 8 or 13 M steps) are copied, so files that are still being written
# never enter Dropbox. Nothing is deleted on either side.
#   powershell -File sync_to_dropbox.ps1                 one pass
#   powershell -File sync_to_dropbox.ps1 -Loop -WatchPid <pid>   repeat every 10 min while <pid> lives
param([switch]$Loop, [int]$WatchPid = 0, [string]$Cond = "p601_150Na_2Mg")
$distro = ((wsl -l -q) -replace "`0", "" | Where-Object { $_.Trim() } | Select-Object -First 1).Trim()
$src = "\\wsl.localhost\$distro\home\cw\md_nucleosome_WT\explicit_ion"
$dst = "D:\Sihyeong\Dropbox\MD nucleosome WT\explicit_ion"
$log = "D:\Sihyeong\MD\nucleosome WT\explicit_ion\sync_to_dropbox.log"
$ends = 4000000, 8000000, 13000000
function Pass {
  $n = 0
  New-Item -ItemType Directory -Force "$dst\stage2\$Cond", "$dst\model", "$dst\stage2\inputs" | Out-Null
  foreach ($d in Get-ChildItem "$src\stage2\$Cond" -Directory -Filter "r*_t*") {
    $pj = Join-Path $d.FullName "progress.json"
    if (-not (Test-Path $pj)) { continue }
    $txt = Get-Content $pj -Raw
    if ($txt -notmatch '(\d+)') { continue }
    $steps = [int64]$Matches[1]
    if ($ends -notcontains $steps) { continue }
    $t = Join-Path "$dst\stage2\$Cond" $d.Name
    $tp = Join-Path $t "progress.json"
    if ((Test-Path $tp) -and ((Get-Content $tp -Raw) -eq $txt)) { continue }
    # progress.json is copied last so that a half-copied window is redone on the next pass
    robocopy $d.FullName $t /E /XF progress.json /R:2 /W:5 /NFL /NDL /NJH /NJS /NP | Out-Null
    if ($LASTEXITCODE -lt 8) { Copy-Item $pj $tp -Force; $n++
      Add-Content $log "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') copied $Cond\$($d.Name) at $steps steps" -Encoding utf8 }
    else { Add-Content $log "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') FAILED $Cond\$($d.Name) robocopy code $LASTEXITCODE" -Encoding utf8 }
  }
  robocopy "$src\stage2\$Cond" "$dst\stage2\$Cond" queue_gpu*.log /R:1 /W:2 /NFL /NDL /NJH /NJS /NP | Out-Null
  robocopy "$src\model" "$dst\model" *.py *.sh /R:1 /W:2 /NFL /NDL /NJH /NJS /NP | Out-Null
  robocopy "$src\stage2\inputs" "$dst\stage2\inputs" /R:1 /W:2 /NFL /NDL /NJH /NJS /NP | Out-Null
  return $n
}
if ($Loop) {
  while ($true) {
    $n = Pass
    if ($WatchPid -and -not (Get-Process -Id $WatchPid -ErrorAction SilentlyContinue)) { break }
    Start-Sleep -Seconds 600
  }
} else { "copied $(Pass) window(s) to $dst" }
