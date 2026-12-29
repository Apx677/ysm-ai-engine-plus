[CmdletBinding()]
param(
    [string]$Model,
    [string]$Fallback = $env:YSM_FALLBACK,
    [switch]$Package
)
$ErrorActionPreference = 'Stop'

function Resolve-YsmPackDirectory([string]$Path, [string]$Option) {
    if ([string]::IsNullOrWhiteSpace($Path)) { throw "Specify $Option with a pack directory containing ysm.json." }
    $dir = (Resolve-Path -LiteralPath $Path).Path
    if (-not (Test-Path -LiteralPath (Join-Path $dir 'ysm.json') -PathType Leaf)) {
        throw "$Option is missing ysm.json in $dir"
    }
    return $dir
}

$parameters = @((Resolve-YsmPackDirectory $Model '-Model'))
if ($Fallback) {
    $parameters += @('--fallback', (Resolve-YsmPackDirectory $Fallback '-Fallback'))
} else {
    Write-Host 'Standalone check. Supply -Fallback for inherited actions.'
}
$tool = if ($Package) { 'ysm-package' } else { 'ysm-validate' }
$exe = if ($env:OS -eq 'Windows_NT') {
    Join-Path $PSScriptRoot ".venv\Scripts\$tool.exe"
} else {
    Join-Path $PSScriptRoot ".venv/bin/$tool"
}
if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) {
    & python -X utf8 (Join-Path $PSScriptRoot 'bootstrap.py')
    if ($LASTEXITCODE -ne 0) { throw 'YSM setup failed.' }
}
$previous = $env:PYTHONUTF8
try {
    $env:PYTHONUTF8 = '1'
    & $exe @parameters
    if ($LASTEXITCODE -ne 0) { throw 'YSM validation or packaging failed.' }
} finally {
    $env:PYTHONUTF8 = $previous
}
