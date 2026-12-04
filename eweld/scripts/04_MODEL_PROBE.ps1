[CmdletBinding()]
param([string]$Root='D:\jeet_eweld',[string]$PythonExe)
$ErrorActionPreference='Stop'
try {
    . (Join-Path $PSScriptRoot '..\..\tools\COMMON.ps1')
    $code=Invoke-PortableBackend -Action 'model-probe' -Root $Root -PythonExe $PythonExe -ScriptDirectory $PSScriptRoot
    exit $code
}
catch { Write-Error $_ -ErrorAction Continue;exit 1 }
