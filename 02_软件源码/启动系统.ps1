param([string]$Python = 'python', [int]$Port = 0)
$ErrorActionPreference = 'Stop'
if (-not $PSBoundParameters.ContainsKey('Python') -and (Test-Path -LiteralPath "$PSScriptRoot\.venv\Scripts\python.exe")) {
    $Python = "$PSScriptRoot\.venv\Scripts\python.exe"
}
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
Push-Location -LiteralPath $PSScriptRoot
try {
    & $Python -B -u launch.py --port $Port
    if ($LASTEXITCODE -ne 0) { throw "Application exited with code $LASTEXITCODE" }
}
finally { Pop-Location }
