# Copy one array run (run_array2.py output) from WSL to Dropbox every 10 min.
# Small files (obs.csv, centres.f32, logs, setup, particles.csv) every pass; system.xml once;
# macro.f32 and all.f32 only when another block of steps (default 2.5 M = 25 ns) has been completed.
# state.chk stays in WSL. Nothing is deleted on either side.
param([string]$Cond, [string]$Run = "run1", [int64]$Block = 2500000, [switch]$Once)
$distro = ((wsl -l -q) -replace "`0", "" | Where-Object { $_.Trim() } | Select-Object -First 1).Trim()
$src = "\\wsl.localhost\$distro\home\cw\md_nucleosome_WT\explicit_ion"
$dst = "D:\Sihyeong\Dropbox\MD nucleosome WT\explicit_ion"
$log = "D:\Sihyeong\MD\nucleosome WT\explicit_ion\sync_to_dropbox.log"
$a = "array\$Cond\$Run"
while ($true) {
  if (Test-Path "$src\$a") {
    New-Item -ItemType Directory -Force "$dst\$a", "$dst\model" | Out-Null
    robocopy "$src\$a" "$dst\$a" /XF state.chk state_tmp.chk macro.f32 all.f32 progress_tmp.json /R:1 /W:2 /NFL /NDL /NJH /NJS /NP | Out-Null
    robocopy "$src\model" "$dst\model" *.py *.sh /R:1 /W:2 /NFL /NDL /NJH /NJS /NP | Out-Null
    $pj = "$src\$a\progress.json"
    if (Test-Path $pj) {
      if ((Get-Content $pj -Raw) -match '(\d+)') {
        $blk = [math]::Floor([int64]$Matches[1] / $Block)
        $mark = "$dst\$a\traj_copied_blocks.txt"
        $have = if (Test-Path $mark) { [int](Get-Content $mark -Raw) } else { -1 }
        if ($blk -gt $have) {
          foreach ($f in "macro.f32", "all.f32") { if (Test-Path "$src\$a\$f") { Copy-Item "$src\$a\$f" "$dst\$a\$f" -Force } }
          Set-Content $mark $blk
          Add-Content $log "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') copied $a macro.f32/all.f32 at $($blk * $Block / 100000) ns" -Encoding utf8
        }
      }
    }
  }
  if ($Once) { break }
  Start-Sleep -Seconds 600
}
