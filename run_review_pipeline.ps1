param(
  [ValidateSet('smoke','ablations','multigraph','full','figures','audit')]
  [string]$Stage = 'smoke'
)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
if (-not (Test-Path 'datasets')) { throw 'Place this script and its Python files in the qgnn_v2.0 folder containing datasets.' }
& python -c 'import torch, sklearn, qiskit, qiskit_machine_learning; print(123)'
if ($LASTEXITCODE -ne 0) { throw 'Qiskit environment not ready. Activate conda Qgnn_env.' }
$runner = 'run_qgnn_review_staged.py'
if (-not (Test-Path $runner)) { throw "Missing $runner" }
$figs = 'make_qgnn_review_figures.py'
switch ($Stage) {
 'smoke' {
   & python -B $runner --mode full --variants quantum --graph-ids timeseries2 --seeds 11 --epochs 5 --patience 5 --learning-rate 0.003 --output results/stage_Q1_quantum_timeseries2
   if ($LASTEXITCODE -ne 0) { throw 'Quantum smoke test failed' }
   & python -B review_completion_audit.py --results-dir results/stage_Q1_quantum_timeseries2
 }
 'ablations' {
   & python -B $runner --mode full --variants noent shallow linear_readout --graph-ids timeseries2 --seeds 11 --epochs 5 --patience 5 --learning-rate 0.003 --output results/stage_Q2_ablations_timeseries2
   if ($LASTEXITCODE -ne 0) { throw 'Ablation smoke tests failed' }
   & python -B review_completion_audit.py --results-dir results/stage_Q2_ablations_timeseries2
 }
 'multigraph' {
   & python -B $runner --mode full --variants quantum classical classical_matched noent shallow linear_readout --graph-ids timeseries2 timeseries3 random-rels_20_1A_returns30007000 --seeds 11 22 33 --epochs 30 --patience 8 --learning-rate 0.003 --output results/stage_Q3_multigraph_3seeds
   if ($LASTEXITCODE -ne 0) { throw 'Multigraph tests failed' }
   & python -B review_completion_audit.py --results-dir results/stage_Q3_multigraph_3seeds
   if ($LASTEXITCODE -eq 0) { & python -B $figs --data-dir datasets --results-dir results/stage_Q3_multigraph_3seeds }
 }
 'full' {
   & python -B $runner --mode full --seeds 11 22 33 44 55 --epochs 70 --patience 10 --learning-rate 0.003 --output results/reviewer_full_70epochs_v2
   if ($LASTEXITCODE -ne 0) { throw 'Full campaign failed' }
   & python -B review_completion_audit.py --results-dir results/reviewer_full_70epochs_v2 --require-full
   if ($LASTEXITCODE -ne 0) { throw 'Coverage audit not complete' }
   & python -B $figs --data-dir datasets --results-dir results/reviewer_full_70epochs_v2
 }
 'figures' {
   & python -B review_completion_audit.py --results-dir results/reviewer_full_70epochs_v2 --require-full
   if ($LASTEXITCODE -ne 0) { throw 'Full campaign not complete: cannot produce final figures.' }
   & python -B $figs --data-dir datasets --results-dir results/reviewer_full_70epochs_v2
 }
 'audit' { & python -B review_completion_audit.py --results-dir results/reviewer_full_70epochs_v2 --require-full }
}
