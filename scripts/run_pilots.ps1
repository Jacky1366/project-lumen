# 試點佇列（scripts\lumen\pilot_queue.py run）的獨立程序執行器
# 先檢查佇列設定（不通過就不開跑），再以 Start-Process 另開隱藏的獨立程序執行整個佇列；
# log 寫到 L:\LumenData\characters\<character>\runs\<run>\pilots\<佇列>\logs\queue_<時間>.out.log／.err.log
# 監看（Jacky 2026-10-24：以程序是否結束為準）：
#   queue_<時間>.launch.json  啟動時寫入（內層程序 PID、log 路徑）
#   queue_<時間>.exit.json    內層程序結束時寫入（成功或失敗、退出碼、最後 20 行 log）
#   監看：python scripts\lumen\watch_job.py --launch <launch.json>（程序結束或狀態檔出現就回報）
# 用法：
#   powershell -ExecutionPolicy Bypass -File C:\Lumen\app\scripts\run_pilots.ps1 -Queue configs\pilots\20261024.yaml
param(
    [Parameter(Mandatory = $true)][string]$Queue,
    [string]$Character = 'luna',
    [string]$LogBase,   # 內部使用：log 路徑（不含副檔名）
    [switch]$Inner      # 內部使用：已在獨立程序中
)
$ErrorActionPreference = 'Stop'
Set-Location C:\Lumen\app
$qc = 'C:\Lumen\envs\qc\Scripts\python.exe'
$env:TMP = 'C:\Lumen\tmp'; $env:TEMP = 'C:\Lumen\tmp'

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
    & $qc -X utf8 scripts\lumen\pilot_queue.py check --queue $Queue --character $Character
    if ($LASTEXITCODE) { Write-Output '佇列設定不通過，不開跑'; exit $LASTEXITCODE }
    $run = (Get-Content $Queue -Encoding UTF8 | Select-String '^run:\s*(\S+)').Matches[0].Groups[1].Value
    $name = [IO.Path]::GetFileNameWithoutExtension($Queue)
    $logs = "L:\LumenData\characters\$Character\runs\$run\pilots\$name\logs"
    New-Item -ItemType Directory -Force $logs | Out-Null
    $out = "$logs\queue_$(Get-Date -Format yyyyMMdd_HHmmss)"
    $p = Start-Process powershell -ArgumentList @('-ExecutionPolicy', 'Bypass', '-File', $PSCommandPath, '-Queue', $Queue,
        '-Character', $Character, '-LogBase', $out, '-Inner') `
        -RedirectStandardOutput "$out.out.log" -RedirectStandardError "$out.err.log" -WindowStyle Hidden -PassThru
    Write-JsonFile "$out.launch.json" ([ordered]@{ job = "pilot_queue $name"; pid = $p.Id; started_at = (Get-Date -Format o);
        out_log = "$out.out.log"; err_log = "$out.err.log"; exit_file = "$out.exit.json" })
    Write-Output "已啟動試點佇列 $name（PID $($p.Id)）；監看：$qc -X utf8 scripts\lumen\watch_job.py --launch $out.launch.json"
    exit 0
}

$rc = $null; $errText = $null
try {
    . "$PSScriptRoot\load_env.ps1"
    & $qc -X utf8 scripts\lumen\pilot_queue.py run --queue $Queue --character $Character
    $rc = $LASTEXITCODE
} catch {
    $errText = "$_"
    if ($null -eq $rc) { $rc = 99 }
} finally {
    Write-JsonFile "$LogBase.exit.json" ([ordered]@{ status = $(if ($rc -eq 0) { 'success' } else { 'failed' }); exit_code = $rc;
        finished_at = (Get-Date -Format o); error = $errText;
        out_tail = (Get-Tail "$LogBase.out.log" 20); err_tail = (Get-Tail "$LogBase.err.log" 20) })
}
exit $rc
