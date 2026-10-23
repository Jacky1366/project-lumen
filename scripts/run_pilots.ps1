# 試點佇列（scripts\lumen\pilot_queue.py run）的獨立程序執行器
# 先檢查佇列設定（不通過就不開跑），再以 Start-Process 另開隱藏的獨立程序執行整個佇列；
# log 寫到 L:\LumenData\characters\<character>\runs\<run>\pilots\<佇列>\logs\
# 用法：
#   powershell -ExecutionPolicy Bypass -File C:\Lumen\app\scripts\run_pilots.ps1 -Queue configs\pilots\20261024.yaml
param(
    [Parameter(Mandatory = $true)][string]$Queue,
    [string]$Character = 'luna',
    [switch]$Inner   # 內部使用：已在獨立程序中
)
$ErrorActionPreference = 'Stop'
Set-Location C:\Lumen\app
$qc = 'C:\Lumen\envs\qc\Scripts\python.exe'
$env:TMP = 'C:\Lumen\tmp'; $env:TEMP = 'C:\Lumen\tmp'

if (-not $Inner) {
    if (-not (Test-Path 'L:\LumenData')) { throw 'L:\LumenData 不存在，請確認 USB 已接上且代號為 L:' }
    & $qc -X utf8 scripts\lumen\pilot_queue.py check --queue $Queue --character $Character
    if ($LASTEXITCODE) { Write-Output '佇列設定不通過，不開跑'; exit $LASTEXITCODE }
    $run = (Get-Content $Queue -Encoding UTF8 | Select-String '^run:\s*(\S+)').Matches[0].Groups[1].Value
    $name = [IO.Path]::GetFileNameWithoutExtension($Queue)
    $logs = "L:\LumenData\characters\$Character\runs\$run\pilots\$name\logs"
    New-Item -ItemType Directory -Force $logs | Out-Null
    $out = "$logs\queue_$(Get-Date -Format yyyyMMdd_HHmmss)"
    $p = Start-Process powershell -ArgumentList @('-ExecutionPolicy', 'Bypass', '-File', $PSCommandPath, '-Queue', $Queue, '-Character', $Character, '-Inner') `
        -RedirectStandardOutput "$out.out.log" -RedirectStandardError "$out.err.log" -WindowStyle Hidden -PassThru
    Write-Output "已啟動試點佇列 $name（PID $($p.Id)）；進度：Get-Content $out.out.log -Wait -Encoding UTF8"
    exit 0
}

. "$PSScriptRoot\load_env.ps1"
& $qc -X utf8 scripts\lumen\pilot_queue.py run --queue $Queue --character $Character
exit $LASTEXITCODE
