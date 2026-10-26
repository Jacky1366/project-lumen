# v01_frontfix（configs\v01_frontfix\experiment.yaml；scripts\lumen\v01_frontfix.py）的獨立程序執行器：
#   warp（qc）→ preflight（comfy）→ ComfyUI → generate（Y、WY 共 10 張）→ 關閉 ComfyUI → score（20 張）→ blind-build → C 槽檢查
#   Qwen RAM 峰值約 30.7 GB：開跑前其他程式全關；不可與 v0.1 正式 500 張同時執行。盲測伺服器另外啟動
# 監看：logs\v01_frontfix_<時間>.launch.json、.exit.json；watch_job.py --launch <launch.json> --once
# 用法：
#   powershell -ExecutionPolicy Bypass -File C:\Lumen\app\scripts\run_v01_frontfix.ps1
param([string]$PonyRun = '20261023_run002', [string]$LogBase, [switch]$Inner)
$ErrorActionPreference = 'Stop'
$logs = 'L:\LumenData\experiments\v01_frontfix\20261026_run001\logs'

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
    $out = "$logs\v01_frontfix_$(Get-Date -Format yyyyMMdd_HHmmss)"
    $p = Start-Process powershell -ArgumentList @('-ExecutionPolicy', 'Bypass', '-File', $PSCommandPath, '-PonyRun', $PonyRun,
        '-LogBase', $out, '-Inner') -RedirectStandardOutput "$out.out.log" -RedirectStandardError "$out.err.log" -WindowStyle Hidden -PassThru
    Write-JsonFile "$out.launch.json" ([ordered]@{ job = 'v01_frontfix'; pid = $p.Id; started_at = (Get-Date -Format o);
        out_log = "$out.out.log"; err_log = "$out.err.log"; exit_file = "$out.exit.json" })
    Write-Output "started v01_frontfix (PID $($p.Id)); watch: C:\Lumen\envs\qc\Scripts\python.exe -X utf8 scripts\lumen\watch_job.py --launch $out.launch.json --once"
    exit 0
}

Set-Location C:\Lumen\app
. "$PSScriptRoot\load_env.ps1"
$env:TMP = 'C:\Lumen\tmp'; $env:TEMP = 'C:\Lumen\tmp'
$qc = 'C:\Lumen\envs\qc\Scripts\python.exe'
$comfy = 'C:\Lumen\envs\comfy\Scripts\python.exe'
$ff = 'scripts\lumen\v01_frontfix.py'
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
    Step $qc @($ff, 'warp') 'warp'
    Step $comfy @($ff, 'preflight') 'preflight'
    Start-Process powershell -ArgumentList '-ExecutionPolicy', 'Bypass', '-File', 'C:\Lumen\app\scripts\start_comfy.ps1', '-SmartMemory' `
        -RedirectStandardOutput "$logs\comfy.out.log" -RedirectStandardError "$logs\comfy.err.log" -WindowStyle Hidden | Out-Null
    $ready = $false
    for ($i = 0; $i -lt 150; $i++) { if (ComfyAlive) { $ready = $true; break }; Start-Sleep 2 }
    if (-not $ready) { throw 'ComfyUI did not start' }
    Log 'ComfyUI ready'
    try { Step $comfy @($ff, 'generate') 'generate (Y, WY)' }
    finally {
        Start-Process powershell -ArgumentList '-ExecutionPolicy', 'Bypass', '-File', 'C:\Lumen\app\scripts\stop_comfy.ps1' -Wait -WindowStyle Hidden
        Log 'ComfyUI stopped'
    }
    Step $qc @($ff, 'score') 'score (20)'
    Step $qc @($ff, 'blind-build') 'blind-build'
    Step $qc @('scripts\lumen\m5_pony.py', 'c-check', '--run', $PonyRun, '--tag', 'v01_frontfix') 'C drive check'
    Log 'v01_frontfix done'
} catch {
    $errText = "$_"; $rc = 1; Log "STOP: $errText"
    try { & $qc -X utf8 scripts\lumen\m5_pony.py c-check --run $PonyRun --tag v01_frontfix_fail } catch {}
} finally {
    Write-JsonFile "$LogBase.exit.json" ([ordered]@{ status = $(if ($rc -eq 0) { 'success' } else { 'failed' }); exit_code = $rc;
        finished_at = (Get-Date -Format o); error = $errText;
        out_tail = (Get-Tail "$LogBase.out.log" 20); err_tail = (Get-Tail "$LogBase.err.log" 20) })
}
exit $rc
