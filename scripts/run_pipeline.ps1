# 一個指令跑完階段 0～7（scripts\lumen\run_pipeline.py）。
# 本腳本會以 Start-Process 另開獨立程序執行（隱藏視窗），輸出寫到該 run 的 logs\pipeline_<時間>.out.log／.err.log，
# 啟動後立刻返回並印出 log 路徑；用 Get-Content <log> -Wait 查看進度。
# 用法：
#   powershell -ExecutionPolicy Bypass -File C:\Lumen\app\scripts\run_pipeline.ps1 -Run 20261021_smoke003 -Seed 20261023
#   ... -DryRun     只列出各階段會跳過或執行
#   ... -Force      全部重跑；-From 5 從階段 5 起重跑；-Until 4 只跑到階段 4（試點不訓練）
# 監看（以程序是否結束為準，2026-10-26 加入）：logs\pipeline_<時間>.launch.json、.exit.json；watch_job.py --launch <launch.json> --once
param(
    [Parameter(Mandatory = $true)][string]$Run,
    [string]$Character = 'luna',
    [string]$Scale = 'smoke',
    [string]$Seed = '',
    [string]$From = '',
    [string]$Until = '',
    [switch]$Force,
    [switch]$DryRun,
    [string]$LogBase,   # 內部使用
    [switch]$Inner   # 內部使用：已在獨立程序中
)
$ErrorActionPreference = 'Stop'
$logs = "L:\LumenData\characters\$Character\runs\$Run\logs"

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
    if (-not (Test-Path 'L:\LumenData')) { throw 'L:\LumenData 不存在，請確認 USB 已接上且代號為 L:' }
    New-Item -ItemType Directory -Force $logs | Out-Null
    $a = @('-ExecutionPolicy', 'Bypass', '-File', $PSCommandPath, '-Run', $Run, '-Character', $Character, '-Scale', $Scale, '-Inner')
    if ($Seed) { $a += @('-Seed', $Seed) }
    if ($From) { $a += @('-From', $From) }
    if ($Until) { $a += @('-Until', $Until) }
    if ($Force) { $a += '-Force' }
    if ($DryRun) { $a += '-DryRun' }
    $out = "$logs\pipeline_$(Get-Date -Format yyyyMMdd_HHmmss)"
    $a += @('-LogBase', $out)
    $p = Start-Process powershell -ArgumentList $a -RedirectStandardOutput "$out.out.log" `
        -RedirectStandardError "$out.err.log" -WindowStyle Hidden -PassThru
    Write-JsonFile "$out.launch.json" ([ordered]@{ job = "pipeline $Run $Scale"; pid = $p.Id; started_at = (Get-Date -Format o);
        out_log = "$out.out.log"; err_log = "$out.err.log"; exit_file = "$out.exit.json" })
    Write-Output "已啟動 run_pipeline（PID $($p.Id)）；監看：C:\Lumen\envs\qc\Scripts\python.exe -X utf8 scripts\lumen\watch_job.py --launch $out.launch.json --once"
    exit 0
}

Set-Location C:\Lumen\app
. "$PSScriptRoot\load_env.ps1"
$env:TMP = 'C:\Lumen\tmp'; $env:TEMP = 'C:\Lumen\tmp'
$py = 'C:\Lumen\envs\qc\Scripts\python.exe'
$a = @('-X', 'utf8', 'scripts\lumen\run_pipeline.py', '--character', $Character, '--run', $Run, '--scale', $Scale)
if ($Seed) { $a += @('--seed', $Seed) }
if ($From) { $a += @('--from', $From) }
if ($Until) { $a += @('--until', $Until) }
if ($Force) { $a += '--force' }
if ($DryRun) { $a += '--dry-run' }
$rc = 1; $errText = $null
try {
    & $py @a
    $rc = $LASTEXITCODE
    if ($rc) { $errText = "run_pipeline.py exit $rc" }
} catch { $errText = "$_"; $rc = 1 }
finally {
    if ($LogBase) {
        Write-JsonFile "$LogBase.exit.json" ([ordered]@{ status = $(if ($rc -eq 0) { 'success' } else { 'failed' }); exit_code = $rc;
            finished_at = (Get-Date -Format o); error = $errText;
            out_tail = (Get-Tail "$LogBase.out.log" 20); err_tail = (Get-Tail "$LogBase.err.log" 20) })
    }
}
exit $rc
