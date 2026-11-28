# Copy the array run from WSL to Dropbox every 10 min. Small files (obs.csv, centres.f32, logs, setup) every pass;
# the bead trajectory macro.f32 only when another 50 ns has been completed, so Dropbox does not re-upload it constantly.
# state.chk (restart file) stays in WSL. Nothing is deleted on either side.
param([string]$Run = "run1", [switch]$Once)
$distro = ((wsl -l -q) -replace "`0", "" | Where-Object { $_.Trim() } | Select-Object -First 1).Trim()
$src = "\\wsl.localhost\$distro\home\cw\md_nucleosome_WT\explicit_ion"
$dst = "D:\Sihyeong\Dropbox\MD nucleosome WT\explicit_ion"
$log = "D:\Sihyeong\MD\nucleosome WT\explicit_ion\sync_to_dropbox.log"
$a = "array\n12_l20_Mg1mM\$Run"
while ($true) {
  New-Item -ItemType Directory -Force "$dst\$a", "$dst\array\n12_l20_tw34.3", "$dst\model" | Out-Null
  robocopy "$src\$a" "$dst\$a" /XF state.chk state_tmp.chk macro.f32 progress_tmp.json /R:1 /W:2 /NFL /NDL /NJH /NJS /NP | Out-Null
  robocopy "$src\array\n12_l20_tw34.3" "$dst\array\n12_l20_tw34.3" /R:1 /W:2 /NFL /NDL /NJH /NJS /NP | Out-Null
  robocopy "$src\model" "$dst\model" *.py *.sh /R:1 /W:2 /NFL /NDL /NJH /NJS /NP | Out-Null
  $pj = "$src\$a\progress.json"
  if (Test-Path $pj) {
    if ((Get-Content $pj -Raw) -match '(\d+)') {
      $blk = [math]::Floor([int64]$Matches[1] / 5000000)
      $mark = "$dst\$a\macro_copied_blocks.txt"
      $have = if (Test-Path $mark) { [int](Get-Content $mark -Raw) } else { -1 }
      if ($blk -gt $have) {
        Copy-Item "$src\$a\macro.f32" "$dst\$a\macro.f32" -Force
        Set-Content $mark $blk
        Add-Content $log "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') copied $a macro.f32 at $($blk * 50) ns" -Encoding utf8
      }
    }
  }
  if ($Once) { break }
  Start-Sleep -Seconds 600
}
