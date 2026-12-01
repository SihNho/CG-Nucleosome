# Local queue on the 2070S. Finished runs are skipped, so rerunning continues where it stopped.
# Done before 2026-11-22 08:30: A openabc, A lammps, B. Then stage `A2` (free extension + kxy 0 clamps).
# 2026-11-22 (user): C and D use a pure constant force, no transverse spring (kxy 0), box 40x40x80.
$OUT = "C:\Users\nossk\flex_runs_local"; $R = "$PSScriptRoot\run_local.ps1"
foreach ($S in "A2","C","D") { & powershell -NoProfile -ExecutionPolicy Bypass -File $R -Stage $S -Rules openabc }
"chain done $(Get-Date)" | Out-File -Append -Encoding unicode "$OUT\batch.log"
