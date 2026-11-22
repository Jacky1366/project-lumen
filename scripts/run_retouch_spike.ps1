# retouch_spike（scripts\lumen\retouch_spike.py）的獨立程序執行器（Jacky 2026-11-09 spike）：
#   preflight（comfy）→ ComfyUI → generate → 關閉 ComfyUI → compose（qc）→ C 槽檢查。prepare 先手動執行
#   -Only <id> 只處理一張（冒煙）；log 寫到 L:\LumenData\experiments\retouch_spike\20261109_run001\logs
# 監看：logs\retouch_spike_<時間>.launch.json、.exit.json；watch_job.py --launch <launch.json> --once
param([string]$Only, [string]$LogBase, [switch]$Inner)
$ErrorActionPreference = 'Stop'
Set-Location C:\Lumen\app
$logs = 'L:\LumenData\experiments\retouch_spike\20261109_run001\logs'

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
    New-Item -ItemType Directory -Force $logs | Out-Null
    $out = "$logs\retouch_spike_$(Get-Date -Format yyyyMMdd_HHmmss)"
    $argv = @('-ExecutionPolicy', 'Bypass', '-File', $PSCommandPath, '-LogBase', $out, '-Inner')
    if ($Only) { $argv += @('-Only', $Only) }
    $p = Start-Process powershell -ArgumentList $argv -RedirectStandardOutput "$out.out.log" -RedirectStandardError "$out.err.log" `
        -WindowStyle Hidden -PassThru
    Write-JsonFile "$out.launch.json" ([ordered]@{ job = 'retouch_spike'; only = $Only; pid = $p.Id; started_at = (Get-Date -Format o);
        out_log = "$out.out.log"; err_log = "$out.err.log"; exit_file = "$out.exit.json" })
    Write-Output "started retouch_spike (PID $($p.Id)); launch: $out.launch.json"
    exit 0
}

. "$PSScriptRoot\load_env.ps1"
$env:TMP = 'C:\Lumen\tmp'; $env:TEMP = 'C:\Lumen\tmp'
$qc = 'C:\Lumen\envs\qc\Scripts\python.exe'
$comfy = 'C:\Lumen\envs\comfy\Scripts\python.exe'
$sp = 'scripts\lumen\retouch_spike.py'
$sel = @(); if ($Only) { $sel = @('--only', $Only) }
function Log($msg) { Write-Output "[$(Get-Date -Format s)] $msg" }
function ComfyAlive { try { Invoke-RestMethod http://127.0.0.1:8188/system_stats -TimeoutSec 2 | Out-Null; return $true } catch { return $false } }
function Step($py, $argv, $what) {
    Log ">> $what"
    & $py -X utf8 @argv
    if ($LASTEXITCODE) { throw "$what failed (exit $LASTEXITCODE)" }
}

$rc = 0; $errText = $null
try {
    if (ComfyAlive) { throw 'ComfyUI is already running (not started by this job)' }
    Step $comfy @($sp, 'generate', '--preflight-only') 'preflight'
    Start-Process powershell -ArgumentList '-ExecutionPolicy', 'Bypass', '-File', 'C:\Lumen\app\scripts\start_comfy.ps1', '-SmartMemory' `
        -RedirectStandardOutput "$logs\comfy.out.log" -RedirectStandardError "$logs\comfy.err.log" -WindowStyle Hidden | Out-Null
    $ready = $false
    for ($i = 0; $i -lt 150; $i++) { if (ComfyAlive) { $ready = $true; break }; Start-Sleep 2 }
    if (-not $ready) { throw 'ComfyUI did not start' }
    Log 'ComfyUI ready'
    try { Step $comfy (@($sp, 'generate') + $sel) 'generate' }
    finally {
        Start-Process powershell -ArgumentList '-ExecutionPolicy', 'Bypass', '-File', 'C:\Lumen\app\scripts\stop_comfy.ps1' -Wait -WindowStyle Hidden
        Log 'ComfyUI stopped'
    }
    Step $qc (@($sp, 'compose') + $sel) 'compose'
    Step $qc @($sp, 'c-check') 'C drive check'
    Log 'retouch_spike done'
} catch {
    $errText = "$_"; $rc = 1; Log "STOP: $errText"
} finally {
    Write-JsonFile "$LogBase.exit.json" ([ordered]@{ status = $(if ($rc -eq 0) { 'success' } else { 'failed' }); exit_code = $rc;
        finished_at = (Get-Date -Format o); error = $errText;
        out_tail = (Get-Tail "$LogBase.out.log" 20); err_tail = (Get-Tail "$LogBase.err.log" 20) })
}
exit $rc
