# model_flex batch on the local RTX 2070 SUPER (Windows port of md_pc/run_batch.sh).
#   powershell -File run_local.ps1 -Stage A|B|C|D -Rules openabc|lammps
# Runs with -Rules lammps get the suffix _L in their folder name. Resumable: finished runs are skipped.
param([string]$Stage = "A", [string]$Rules = "openabc")
$ErrorActionPreference = "Continue"
$W   = "F:\Dropbox\MD nucleosome WT"
$M   = "$W\explicit_ion\model_flex"
$OUT = if ($env:OUT) { $env:OUT } else { "C:\Users\nossk\flex_runs_local" }
$PC  = "$W\explicit_ion\lmp_ref\forcefield\proteinDna_pairCoeff.in_ppmj_ions_nopdnalj"
if (-not (Test-Path $PC)) { $PC = "C:\Users\nossk\AppData\Local\Temp\claude\e46ad1d5c99b328b\49013a53-7388-4c52-abad-941df7b33e97\scratchpad\dl_paircoeff\proteinDna_pairCoeff.in_ppmj_ions_nopdnalj" }
$RF  = "$W\explicit_ion\lmp_ref\groupsDefinition\group_rigid_innerlayer.txt"
$TPL = "$W\explicit_ion\array\n12_l20_Mg1mM\run1\cg_dna_template.pdb"
$ARR = "$W\explicit_ion\array\n12_l20_tw34.3"
$sfx = if ($Rules -eq "lammps") { "_L" } else { "" }

$sp = "C:\Users\nossk\AppData\Local\Programs\Python\Python312\Lib\site-packages\nvidia"
$dirs = (Get-ChildItem $sp -Directory | ForEach-Object { "$($_.FullName)\bin" }) + "$sp\cuda_nvcc\nvvm\bin"
$env:PATH = (($dirs | Where-Object { Test-Path $_ }) -join ";") + ";" + $env:PATH

New-Item -ItemType Directory -Force $OUT | Out-Null
$COMMON = @("--pair-coeff", $PC, "--platform", "CUDA", "--device", "0", "--na", "150", "--mg", "2", "--dna-rules", $Rules)
$NUC = @("--array", $ARR, "--k", "5", "--nrl", "167", "--flank", "20", "--template", $TPL, "--rigid-file", $RF)

function Write-Batch($s) { $s | Tee-Object -FilePath "$OUT\batch.log" -Append }
function Invoke-Run($name, [string[]]$extra) {
  $name = "$name$sfx"; $d = "$OUT\$name"; $log = "$d\run.log"
  if ((Test-Path $log) -and (Select-String -Path $log -Pattern '^finished$' -Quiet)) { "skip $name (finished)"; return }
  New-Item -ItemType Directory -Force $d | Out-Null
  Write-Batch "=== $name  $(Get-Date)"
  & python "$M\pull_mono.py" $d @COMMON @extra 2>&1 | ForEach-Object { "$_" } |
    Where-Object { $_ -notmatch 'Warning' } | Tee-Object -FilePath $log -Append
  if ($LASTEXITCODE -ne 0) { Write-Batch "!!! $name exit $LASTEXITCODE  $(Get-Date)" }
}

function Invoke-Extend($name, [string[]]$extra) {   # no "finished" skip: pull_mono itself stops at --ns
  $name = "$name$sfx"; $d = "$OUT\$name"
  Write-Batch "=== extend $name  $(Get-Date)"
  & python "$M\pull_mono.py" $d @COMMON @extra 2>&1 | ForEach-Object { "$_" } |
    Where-Object { $_ -notmatch 'Warning' } | Tee-Object -FilePath "$d\run.log" -Append
}

if ($Stage -notin "A","A2" -and-not (Test-Path $RF)) { Write-Batch "!!! stage $Stage needs $RF (missing)  $(Get-Date)"; exit 2 }
switch ($Stage) {
  "A" {
    Invoke-Run "bare150_free" @("--bare","150","--bare-start","100","--template",$TPL,"--mode","free","--box","70,70,70","--ns","50")
    foreach ($F in "0.5","1","2","5","10") {
      Invoke-Run "bare200_F$F" @("--bare","200","--bare-start","100","--template",$TPL,"--mode","clamp","--force",$F,"--box","30,30,80","--ns","20","--max-ext","1000") }
  }
  "B" {
    Invoke-Run "mono_fdcheck" ($NUC + @("--mode","free","--box","30,30,40","--fd-check","5"))
    Invoke-Run "mono_free" ($NUC + @("--mode","free","--box","40,40,40","--ns","20"))
  }
  "A2" {   # DNA stiffness redo (2026-11-22). Clamps first, then the free run extended in place to 150 ns.
    # 2026-11-22: the stage-A clamps used the default transverse spring on end 2 (kxy 0.5 pN/nm, ~70x the chain's own
    # transverse stiffness F/L at 0.5 pN), which suppresses bending fluctuations and inflates extension and Lp.
    # The bare-DNA clamps are redone without it (kxy 0), in a wider box so the free end can wander laterally.
    foreach ($F in "0.5","1","2","5","10") {
      Invoke-Run "bare200k0_F$F" @("--bare","200","--bare-start","100","--template",$TPL,"--mode","clamp","--force",$F,"--kxy","0","--box","40,40,80","--ns","40","--max-ext","1000") }
    Invoke-Extend "bare150_free" @("--bare","150","--bare-start","100","--template",$TPL,"--mode","free","--box","70,70,70","--ns","150")
  }
  "C" { foreach ($F in "2","4","6","8","10","12") {
      Invoke-Run "mono_clamp_F$F" ($NUC + @("--mode","clamp","--force",$F,"--kxy","0","--box","40,40,80","--ns","100","--seed","1")) } }
  "D" { foreach ($S in "1","2") {
      Invoke-Run "mono_vel0.5_s$S" ($NUC + @("--mode","velocity","--v","0.5","--kv","10","--kxy","0","--box","40,40,80","--ns","120","--seed",$S))
      Invoke-Run "mono_ramp0.3_s$S" ($NUC + @("--mode","ramp","--force","0","--rate","0.3","--kxy","0","--box","40,40,80","--ns","100","--seed",$S)) } }
}
Write-Batch "stage $Stage ($Rules) done $(Get-Date)"
