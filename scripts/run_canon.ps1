# Canon v1.0 candidate generation (issue #5; configs\canon\v1.yaml; scripts\lumen\canon.py). Independent process.
#   -Stage pilot : plan -> ComfyUI: smoke 3 -> score -> smoke-check -> ComfyUI: pilot (to 20) -> score -> import -> pool
#                  -> build-screen gen pilot  (rule 1: STOP here; full batch only after Jacky approves the pilot)
#   -Stage full  : ComfyUI: full (remaining 200) -> score -> import -> pool -> build-screen gen full
# Logs: L:\LumenData\experiments\canon_v1\<gen_run>\logs\canon_<stage>_<time>.launch.json / .exit.json / .out.log
# Usage:
#   powershell -ExecutionPolicy Bypass -File C:\Lumen\app\scripts\run_canon.ps1 -Stage pilot
param(
    [Parameter(Mandatory = $true)][ValidateSet('pilot', 'full')][string]$Stage,
    [string]$GenRun = '20261124_gen001',
    [string]$LogBase,   # internal
    [switch]$Inner
)
$ErrorActionPreference = 'Stop'
$od = "L:\LumenData\experiments\canon_v1\$GenRun"
$logs = "$od\logs"

function Write-JsonFile($path, $obj) {
    [IO.File]::WriteAllText($path, ($obj | ConvertTo-Json -Depth 4), (New-Object Text.UTF8Encoding $false))
}
function Get-Tail($path, $n) {
    if (-not (Test-Path $path)) { return @() }
    $fs = [IO.File]::Open($path, 'Open', 'Read', 'ReadWrite')
    try { $lines = (New-Object IO.StreamReader($fs, [Text.Encoding]::UTF8)).ReadToEnd() -split "`r?`n" } finally { $fs.Close() }
    return @($lines | Where-Object { $_ -ne '' } | Select-Object -Last $n)
}

if (-not $Inner) {
    if (-not (Test-Path 'L:\LumenData')) { throw 'L:\LumenData not found (USB drive L:)' }
    New-Item -ItemType Directory -Force $logs | Out-Null
    $out = "$logs\canon_$($Stage)_$(Get-Date -Format yyyyMMdd_HHmmss)"
    $p = Start-Process powershell -ArgumentList @('-ExecutionPolicy', 'Bypass', '-File', $PSCommandPath, '-Stage', $Stage, '-GenRun', $GenRun,
        '-LogBase', $out, '-Inner') -RedirectStandardOutput "$out.out.log" -RedirectStandardError "$out.err.log" -WindowStyle Hidden -PassThru
    Write-JsonFile "$out.launch.json" ([ordered]@{ job = "canon_$Stage"; pid = $p.Id; started_at = (Get-Date -Format o);
        out_log = "$out.out.log"; err_log = "$out.err.log"; exit_file = "$out.exit.json" })
    Write-Output "started canon $Stage, PID $($p.Id); log $out.out.log"
    exit 0
}

[Console]::OutputEncoding = New-Object Text.UTF8Encoding $false
Set-Location C:\Lumen\app
. "$PSScriptRoot\load_env.ps1"
$env:TMP = 'C:\Lumen\tmp'; $env:TEMP = 'C:\Lumen\tmp'
$qc = 'C:\Lumen\envs\qc\Scripts\python.exe'
$comfy = 'C:\Lumen\envs\comfy\Scripts\python.exe'
$c = 'scripts\lumen\canon.py'
function Log($msg) { Write-Output "[$(Get-Date -Format s)] $msg" }
function ComfyAlive { try { Invoke-RestMethod http://127.0.0.1:8188/system_stats -TimeoutSec 2 | Out-Null; return $true } catch { return $false } }
function Step($py, $argv, $what) {
    Log ">> $what"
    & $py -X utf8 @argv
    if ($LASTEXITCODE) { throw "$what failed (exit $LASTEXITCODE)" }
}
function Cn($mode, $what, [string[]]$extra = @(), $py = $qc) { Step $py (@($c, $mode) + $extra) $what }
function WithComfy($tag, [scriptblock]$body) {
    Start-Process powershell -ArgumentList '-ExecutionPolicy', 'Bypass', '-File', 'C:\Lumen\app\scripts\start_comfy.ps1', '-SmartMemory' `
        -RedirectStandardOutput "$logs\comfy_$tag.out.log" -RedirectStandardError "$logs\comfy_$tag.err.log" -WindowStyle Hidden | Out-Null
    $ready = $false
    for ($i = 0; $i -lt 150; $i++) { if (ComfyAlive) { $ready = $true; break }; Start-Sleep 2 }
    if (-not $ready) { throw "ComfyUI ($tag) did not start" }
    Log "ComfyUI ($tag) ready"
    try { & $body }
    finally {
        Start-Process powershell -ArgumentList '-ExecutionPolicy', 'Bypass', '-File', 'C:\Lumen\app\scripts\stop_comfy.ps1' -Wait -WindowStyle Hidden
        Log "ComfyUI ($tag) stopped"
    }
}

$rc = 0; $errText = $null
try {
    if (ComfyAlive) { throw 'ComfyUI is already running (not started by this job)' }
    if ($Stage -eq 'pilot') {
        Cn 'plan' 'plan'
        WithComfy 'smoke' { Cn 'generate' 'generate smoke (3)' @('--scale', 'smoke') $comfy }
        Cn 'score' 'score (smoke)'
        Cn 'smoke-check' 'smoke-check'
        WithComfy 'pilot' { Cn 'generate' 'generate pilot (to 20)' @('--scale', 'pilot') $comfy }
        Cn 'score' 'score (pilot)'
        Cn 'import' 'import to lumen.db'
        Cn 'pool' 'pool'
        Cn 'build-screen' 'build-screen gen pilot' @('--source', 'gen', '--scale', 'pilot')
        Log 'canon pilot done (full batch waits for Jacky)'
    } else {
        WithComfy 'full' { Cn 'generate' 'generate full' @('--scale', 'full') $comfy }
        Cn 'score' 'score (full)'
        Cn 'import' 'import to lumen.db'
        Cn 'pool' 'pool'
        Cn 'build-screen' 'build-screen gen full' @('--source', 'gen', '--scale', 'full')
        Log 'canon full done'
    }
} catch {
    $errText = "$_"
    $rc = 1
    Log "STOP: $errText"
} finally {
    Write-JsonFile "$LogBase.exit.json" ([ordered]@{ status = $(if ($rc -eq 0) { 'success' } else { 'failed' }); exit_code = $rc;
        finished_at = (Get-Date -Format o); error = $errText;
        out_tail = (Get-Tail "$LogBase.out.log" 20); err_tail = (Get-Tail "$LogBase.err.log" 20) })
}
exit $rc
