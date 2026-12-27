$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$env:PYTHONPATH="$(Resolve-Path ../dc-libs);$PSScriptRoot/deps"
$python="F:/Anaconda3/envs/pantograph/python.exe"
& $python -u run.py
if ($LASTEXITCODE) {throw 'Generation failed'}
& $python report.py
if ($LASTEXITCODE) {throw 'Report failed'}
