[CmdletBinding()]
param(
    [Parameter(Mandatory = $true, Position = 0, ValueFromRemainingArguments = $true)]
    [string[]]$PipelineArguments,

    [string]$PythonPath = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$pluginRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
$pipelineRoot = Join-Path $pluginRoot "training\voice-dataset-pipeline"
$pipelineProject = Join-Path $pipelineRoot "pyproject.toml"

if (-not (Test-Path -LiteralPath $pipelineProject -PathType Leaf)) {
    throw (
        "训练管线子模块尚未初始化。请在插件目录运行：" +
        " git submodule update --init --recursive"
    )
}

if ([string]::IsNullOrWhiteSpace($PythonPath)) {
    $PythonPath = Join-Path $pipelineRoot ".venv\Scripts\python.exe"
}
$resolvedPython = (Resolve-Path -LiteralPath $PythonPath -ErrorAction Stop).Path
if (-not (Test-Path -LiteralPath $resolvedPython -PathType Leaf)) {
    throw "训练管线 Python 不存在：$resolvedPython"
}

$previousPythonUtf8 = $env:PYTHONUTF8
Push-Location -LiteralPath $pipelineRoot
try {
    $env:PYTHONUTF8 = "1"
    & $resolvedPython -m voice_dataset_pipeline @PipelineArguments
    if ($LASTEXITCODE -ne 0) {
        throw "voice-dataset 退出码：$LASTEXITCODE"
    }
}
finally {
    Pop-Location
    if ($null -eq $previousPythonUtf8) {
        Remove-Item -LiteralPath Env:PYTHONUTF8 -ErrorAction SilentlyContinue
    }
    else {
        $env:PYTHONUTF8 = $previousPythonUtf8
    }
}
