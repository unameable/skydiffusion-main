param(
    [Parameter(Mandatory=$true)]
    [ValidateSet('Check','Train','Resume','Evaluate','Predict')]
    [string]$Action,
    [ValidateRange(1,10000000)]
    [int]$Steps = 6000,
    [string]$RunDirectory,
    [ValidateSet('Baseline','Multiscale')]
    [string]$Model = 'Baseline'
)
$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
$pythonPath = 'F:\anconda\envs\skydiffusion\python.exe'
$datasetRoot = 'G:\datasets\WHU_OMVS\train\train'
$splitDirectory = Join-Path $projectRoot 'data_splits/source_depth_spatial_20261118'
$trainManifest = Join-Path $splitDirectory 'train_manifest.json'
$holdoutManifest = Join-Path $splitDirectory 'holdout_manifest.json'
if (-not $RunDirectory) {
    $RunDirectory = if ($Model -eq 'Multiscale') { 'training_runs/source_depth_multiscale_20261120' } else { 'training_runs/source_depth_spatial_20261118' }
}
$architecture = $Model.ToLowerInvariant()
$runPath = if ([IO.Path]::IsPathRooted($RunDirectory)) { $RunDirectory } else { Join-Path $projectRoot $RunDirectory }
$checkpointPath = Join-Path $runPath 'last.pt'
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'

foreach ($path in @($pythonPath,$datasetRoot,$trainManifest,$holdoutManifest)) {
    if (-not (Test-Path -LiteralPath $path)) { throw "Required path missing: $path" }
}
$report = Get-Content -LiteralPath (Join-Path $splitDirectory 'split_report.json') -Raw -Encoding UTF8 | ConvertFrom-Json
foreach ($name in @('train_manifest.json','holdout_manifest.json','buffer_manifest.json')) {
    $actualHash = (Get-FileHash -LiteralPath (Join-Path $splitDirectory $name) -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actualHash -ne $report.manifests_sha256.$name) { throw "Frozen split was modified: $name" }
}
if ($Action -eq 'Check') {
    Write-Output "Frozen split verified: $($report.counts.train) train / $($report.counts.holdout) holdout."
    Write-Output "Minimum source footprint XY gap: $($report.minimum_cross_partition_gap)"
    Write-Output "Python: $pythonPath"
    Write-Output "Model: $architecture"
    Write-Output "Run directory: $runPath"
    Write-Output 'No training or evaluation has been started.'
    return
}
if ($Action -eq 'Train' -and (Test-Path -LiteralPath $runPath)) {
    throw 'Run directory exists. Use -Action Resume or choose a new -RunDirectory.'
}
if ($Action -ne 'Train' -and -not (Test-Path -LiteralPath $checkpointPath)) {
    throw "Checkpoint missing: $checkpointPath"
}
$scriptPath = Join-Path $projectRoot 'bev_source_depth_train.py'
if ($Action -in @('Train','Resume')) {
    $pythonArgs = @($scriptPath,'train','--root',$datasetRoot,'--manifest',$trainManifest,
        '--output',$runPath,'--steps',"$Steps",'--eval-every','500','--limit','0','--device','cuda')
    if ($Action -eq 'Resume') { $pythonArgs += @('--resume',$checkpointPath) }
} else {
    $mode = if ($Action -eq 'Evaluate') { 'evaluate' } else { 'predict' }
    $suffix = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
    $outputPath = Join-Path $runPath ($mode + '_holdout_' + $suffix)
    $pythonArgs = @($scriptPath,$mode,'--root',$datasetRoot,'--manifest',$holdoutManifest,
        '--output',$outputPath,'--checkpoint',$checkpointPath,'--limit','0','--device','cuda')
}
$pythonArgs += @('--architecture',$architecture)
& $pythonPath @pythonArgs
if ($LASTEXITCODE -ne 0) { throw "Python exited with code $LASTEXITCODE" }
if ($Action -in @('Train','Resume')) {
    Write-Output "Checkpoint saved to: $checkpointPath"
    Write-Output "Next: evaluate the 16 held-out groups with -Action Evaluate -Model $Model -RunDirectory '$RunDirectory'."
} else {
    Write-Output "Results saved to: $outputPath"
}
