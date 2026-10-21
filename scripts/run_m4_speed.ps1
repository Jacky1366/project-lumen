# M4 訓練加速測試執行器（docs/m3-plan.md C 節；configs\m4\speedtest.yaml）：
#   準備 → 文字條件比對（不通過就不訓練）→ T0、T1、T2 各 20 步 → T3（只在 T1、T2 都未達本機門檻時）→ 報告
#   任何一步失敗就停止；ComfyUI 必須關閉
# 本腳本會以 Start-Process 另開獨立程序執行（隱藏視窗），log 寫到 L:\LumenData\experiments\m4_speed\<session>\logs\
# 用法：
#   powershell -ExecutionPolicy Bypass -File C:\Lumen\app\scripts\run_m4_speed.ps1 -Session 20261021_speed001
param(
    [Parameter(Mandatory = $true)][string]$Session,
    [switch]$Inner   # 內部使用：已在獨立程序中
)
$ErrorActionPreference = 'Stop'
$sd = "L:\LumenData\experiments\m4_speed\$Session"
$logs = "$sd\logs"

if (-not $Inner) {
    if (-not (Test-Path 'L:\LumenData')) { throw 'L:\LumenData 不存在，請確認 USB 已接上且代號為 L:' }
    New-Item -ItemType Directory -Force $logs | Out-Null
    $out = "$logs\speed_$(Get-Date -Format yyyyMMdd_HHmmss)"
    $p = Start-Process powershell -ArgumentList @('-ExecutionPolicy', 'Bypass', '-File', $PSCommandPath, '-Session', $Session, '-Inner') `
        -RedirectStandardOutput "$out.out.log" -RedirectStandardError "$out.err.log" -WindowStyle Hidden -PassThru
    Write-Output "已啟動訓練加速測試（PID $($p.Id)）；進度：Get-Content $out.out.log -Wait -Encoding UTF8"
    exit 0
}

Set-Location C:\Lumen\app
. "$PSScriptRoot\load_env.ps1"
$env:TMP = 'C:\Lumen\tmp'; $env:TEMP = 'C:\Lumen\tmp'
$env:PYTHONIOENCODING = 'utf-8'
$qc = 'C:\Lumen\envs\qc\Scripts\python.exe'
$comfy = 'C:\Lumen\envs\comfy\Scripts\python.exe'
$train = 'C:\Lumen\envs\train\Scripts\python.exe'
$check = 'scripts\lumen\check_text_cond.py'
$speed = 'scripts\m4_speedtest.py'

function Log($msg) { Write-Output "[$(Get-Date -Format s)] $msg" }
function Step($py, [string[]]$a) {
    Log ">> $($a -join ' ')"
    & $py -X utf8 @a
    if ($LASTEXITCODE) { Log "失敗（結束代碼 $LASTEXITCODE），停止"; exit $LASTEXITCODE }
}

try { Invoke-RestMethod http://127.0.0.1:8188/system_stats -TimeoutSec 2 | Out-Null; Log 'ComfyUI 仍在執行；請先執行 stop_comfy.ps1，停止'; exit 2 } catch {}
Step $qc @($speed, 'prepare', '--session', $Session)
$tc = @('--run', $Session, '--dir', $sd)
Step $qc (@($check, 'prepare') + $tc)
Step $comfy (@($check, 'comfy') + $tc)
Step $train (@($check, 'aitk', '--tag', 'after') + $tc)
Step $qc (@($check, 'compare', '--tag', 'after') + $tc)
foreach ($t in 'T0', 'T1', 'T2', 'T3') {
    & $qc -X utf8 $speed should-run --session $Session --test $t
    if ($LASTEXITCODE -eq 10) { Log "$t 不跑（條件式）"; continue }
    if ($LASTEXITCODE) { Log "should-run 失敗（$LASTEXITCODE），停止"; exit $LASTEXITCODE }
    Log "=== $t"
    Step $train @($speed, 'train', '--session', $Session, '--test', $t)
}
Step $qc @($speed, 'report', '--session', $Session)
Log '全部完成'
exit 0
