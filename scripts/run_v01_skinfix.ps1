# v01_skinfix（configs\v01_skinfix\experiment.yaml；scripts\lumen\v01_skinfix.py）的獨立程序執行器（qc 環境，CPU，不載入生成模型）：
#   process（W4、W6 → S、W4S、W6S，含身份保護退回）→ score（24 張）→ blind-build → c-check。prepare 先手動執行；盲測伺服器另外啟動
# 監看：logs\v01_skinfix_<時間>.launch.json、.exit.json；watch_job.py --launch <launch.json> --once
# 用法：
#   powershell -ExecutionPolicy Bypass -File C:\Lumen\app\scripts\run_v01_skinfix.ps1
param([string]$LogBase, [switch]$Inner)
$ErrorActionPreference = 'Stop'
$logs = 'L:\LumenData\experiments\v01_skinfix\20261031_run001\logs'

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
    $out = "$logs\v01_skinfix_$(Get-Date -Format yyyyMMdd_HHmmss)"
    $p = Start-Process powershell -ArgumentList @('-ExecutionPolicy', 'Bypass', '-File', $PSCommandPath, '-LogBase', $out, '-Inner') `
        -RedirectStandardOutput "$out.out.log" -RedirectStandardError "$out.err.log" -WindowStyle Hidden -PassThru
    Write-JsonFile "$out.launch.json" ([ordered]@{ job = 'v01_skinfix'; pid = $p.Id; started_at = (Get-Date -Format o);
        out_log = "$out.out.log"; err_log = "$out.err.log"; exit_file = "$out.exit.json" })
    Write-Output "started v01_skinfix (PID $($p.Id)); watch: C:\Lumen\envs\qc\Scripts\python.exe -X utf8 scripts\lumen\watch_job.py --launch $out.launch.json --once"
    exit 0
}

Set-Location C:\Lumen\app
. "$PSScriptRoot\load_env.ps1"
$env:TMP = 'C:\Lumen\tmp'; $env:TEMP = 'C:\Lumen\tmp'
$qc = 'C:\Lumen\envs\qc\Scripts\python.exe'
$sf = 'scripts\lumen\v01_skinfix.py'
function Log($msg) { Write-Output "[$(Get-Date -Format s)] $msg" }
function Step($argv, $what) {
    Log ">> $what"
    & $qc -X utf8 @argv
    if ($LASTEXITCODE) { throw "$what failed (exit $LASTEXITCODE)" }
}

$rc = 0; $errText = $null
try {
    Step @($sf, 'process') 'process (W4, W6, S, W4S, W6S)'
    Step @($sf, 'score') 'score (24)'
    Step @($sf, 'blind-build') 'blind-build'
    Step @($sf, 'c-check') 'C drive check'
    Log 'v01_skinfix done'
} catch {
    $errText = "$_"; $rc = 1; Log "STOP: $errText"
} finally {
    Write-JsonFile "$LogBase.exit.json" ([ordered]@{ status = $(if ($rc -eq 0) { 'success' } else { 'failed' }); exit_code = $rc;
        finished_at = (Get-Date -Format o); error = $errText;
        out_tail = (Get-Tail "$LogBase.out.log" 20); err_tail = (Get-Tail "$LogBase.err.log" 20) })
}
exit $rc
