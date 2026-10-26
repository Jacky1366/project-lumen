# 遮罩訓練 20 步冒煙（configs\mask_smoke.yaml；scripts\lumen\mask_smoke.py）的獨立程序執行器：train 環境執行 mask_smoke.py train
# （prepare 先在 qc 環境執行過）。監看：logs\mask_smoke_<時間>.launch.json、.exit.json；watch_job.py --launch <launch.json> --once
# 用法：
#   powershell -ExecutionPolicy Bypass -File C:\Lumen\app\scripts\run_mask_smoke.ps1
param([string]$LogBase, [switch]$Inner)
$ErrorActionPreference = 'Stop'
$logs = 'L:\LumenData\experiments\mask_smoke\20261026_run001\logs'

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
    $out = "$logs\mask_smoke_$(Get-Date -Format yyyyMMdd_HHmmss)"
    $p = Start-Process powershell -ArgumentList @('-ExecutionPolicy', 'Bypass', '-File', $PSCommandPath, '-LogBase', $out, '-Inner') `
        -RedirectStandardOutput "$out.out.log" -RedirectStandardError "$out.err.log" -WindowStyle Hidden -PassThru
    Write-JsonFile "$out.launch.json" ([ordered]@{ job = 'mask_smoke'; pid = $p.Id; started_at = (Get-Date -Format o);
        out_log = "$out.out.log"; err_log = "$out.err.log"; exit_file = "$out.exit.json" })
    Write-Output "started mask_smoke (PID $($p.Id)); watch: C:\Lumen\envs\qc\Scripts\python.exe -X utf8 scripts\lumen\watch_job.py --launch $out.launch.json --once"
    exit 0
}

Set-Location C:\Lumen\app
. "$PSScriptRoot\load_env.ps1"
$env:TMP = 'C:\Lumen\tmp'; $env:TEMP = 'C:\Lumen\tmp'
$rc = 0; $errText = $null
try {
    Write-Output "[$(Get-Date -Format s)] >> mask_smoke train"
    & C:\Lumen\envs\train\Scripts\python.exe -X utf8 scripts\lumen\mask_smoke.py train
    if ($LASTEXITCODE) { throw "mask_smoke train failed (exit $LASTEXITCODE)" }
    Write-Output "[$(Get-Date -Format s)] mask_smoke done"
} catch { $errText = "$_"; $rc = 1; Write-Output "STOP: $errText" }
finally {
    Write-JsonFile "$LogBase.exit.json" ([ordered]@{ status = $(if ($rc -eq 0) { 'success' } else { 'failed' }); exit_code = $rc;
        finished_at = (Get-Date -Format o); error = $errText;
        out_tail = (Get-Tail "$LogBase.out.log" 20); err_tail = (Get-Tail "$LogBase.err.log" 20) })
}
exit $rc
