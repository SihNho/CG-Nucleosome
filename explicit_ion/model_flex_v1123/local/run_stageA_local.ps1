# Stage A (G1, bare-DNA stiffness) on the local RTX 2070 SUPER, openabc DNA rules.
# Same commands as md_pc/run_batch.sh stage A. Resumable: finished runs are skipped.
#   powershell -File run_stageA_local.ps1
$ErrorActionPreference = "Continue"
$W   = "F:\Dropbox\MD nucleosome WT"
$M   = "$W\explicit_ion\model_flex"
$OUT = if ($env:OUT) { $env:OUT } else { "C:\Users\nossk\flex_runs_local" }
$PC  = "C:\Users\nossk\AppData\Local\Temp\claude\e46ad1d5c99b328b\49013a53-7388-4c52-abad-941df7b33e97\scratchpad\dl_paircoeff\proteinDna_pairCoeff.in_ppmj_ions_nopdnalj"
$TPL = "$W\explicit_ion\array\n12_l20_Mg1mM\run1\cg_dna_template.pdb"

# pip CUDA 12 DLLs must be on PATH for the OpenMM CUDA plugin
$sp = "C:\Users\nossk\AppData\Local\Programs\Python\Python312\Lib\site-packages\nvidia"
$dirs = (Get-ChildItem $sp -Directory | ForEach-Object { "$($_.FullName)\bin" }) + "$sp\cuda_nvcc\nvvm\bin"
$env:PATH = (($dirs | Where-Object { Test-Path $_ }) -join ";") + ";" + $env:PATH

New-Item -ItemType Directory -Force $OUT | Out-Null
$COMMON = @("--pair-coeff", $PC, "--platform", "CUDA", "--device", "0", "--na", "150", "--mg", "2")

function Invoke-Run($name, [string[]]$extra) {
  $d = "$OUT\$name"; $log = "$d\run.log"
  if ((Test-Path $log) -and (Select-String -Path $log -Pattern '^finished$' -Quiet)) { "skip $name (finished)"; return }
  New-Item -ItemType Directory -Force $d | Out-Null
  "=== $name  $(Get-Date)" | Tee-Object -FilePath "$OUT\batch.log" -Append
  & python "$M\pull_mono.py" $d @COMMON @extra 2>&1 | ForEach-Object { "$_" } |
    Where-Object { $_ -notmatch 'Warning' } | Tee-Object -FilePath $log -Append
}

Invoke-Run "bare150_free" @("--bare","150","--bare-start","100","--template",$TPL,"--mode","free","--box","70,70,70","--ns","50")
foreach ($F in "0.5","1","2","5","10") {
  Invoke-Run "bare200_F$F" @("--bare","200","--bare-start","100","--template",$TPL,"--mode","clamp","--force",$F,"--box","30,30,80","--ns","20")
}
"stage A done $(Get-Date)" | Tee-Object -FilePath "$OUT\batch.log" -Append
