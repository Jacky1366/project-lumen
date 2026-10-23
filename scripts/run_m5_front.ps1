# m5_front 實驗執行器（configs\m5_front\experiment.yaml）：
#   prepare → dry-run → 冒煙 3 張（生成 → 評分 → check-smoke）→ 正式 48 張 → 評分 → 並排圖 → 盲測頁
#   任何一步失敗就停止（冒煙不通過不跑正式、不修改後重跑）；盲測伺服器不在此啟動
# 生成前檢查 VRAM／RAM：不足就等 5 分鐘再查，最多重試 3 次（m5_front.py preflight）
# 本腳本會以 Start-Process 另開獨立程序執行（隱藏視窗），log 寫到 L:\LumenData\experiments\m5_front\<run>\logs\
# 用法：
#   powershell -ExecutionPolicy Bypass -File C:\Lumen\app\scripts\run_m5_front.ps1 -Run 20261023_run001
param(
    [Parameter(Mandatory = $true)][string]$Run,
    [switch]$Inner   # 內部使用：已在獨立程序中
)
$ErrorActionPreference = 'Stop'
$logs = "L:\LumenData\experiments\m5_front\$Run\logs"

if (-not $Inner) {
    if (-not (Test-Path 'L:\LumenData')) { throw 'L:\LumenData 不存在，請確認 USB 已接上且代號為 L:' }
    New-Item -ItemType Directory -Force $logs | Out-Null
    $out = "$logs\m5_front_$(Get-Date -Format yyyyMMdd_HHmmss)"
    $p = Start-Process powershell -ArgumentList @('-ExecutionPolicy', 'Bypass', '-File', $PSCommandPath, '-Run', $Run, '-Inner') `
        -RedirectStandardOutput "$out.out.log" -RedirectStandardError "$out.err.log" -WindowStyle Hidden -PassThru
    Write-Output "已啟動 m5_front（PID $($p.Id)）；進度：Get-Content $out.out.log -Wait -Encoding UTF8"
    exit 0
}

Set-Location C:\Lumen\app
. "$PSScriptRoot\load_env.ps1"
$env:TMP = 'C:\Lumen\tmp'; $env:TEMP = 'C:\Lumen\tmp'
$comfy = 'C:\Lumen\envs\comfy\Scripts\python.exe'
$qc = 'C:\Lumen\envs\qc\Scripts\python.exe'
$cfg = 'configs\m5_front\experiment.yaml'
$m5 = 'scripts\lumen\m5_front.py'

function Log($msg) { Write-Output "[$(Get-Date -Format s)] $msg" }
function Step($py, [string[]]$a) {
    Log ">> $($a -join ' ')"
    & $py -X utf8 @a
    if ($LASTEXITCODE) { Log "失敗（結束代碼 $LASTEXITCODE），停止"; Stop-Comfy; exit $LASTEXITCODE }
}
function Test-Comfy { try { Invoke-RestMethod http://127.0.0.1:8188/system_stats -TimeoutSec 2 | Out-Null; $true } catch { $false } }
function Start-Comfy($tag) {
    Start-Process powershell -ArgumentList '-ExecutionPolicy', 'Bypass', '-File', 'C:\Lumen\app\scripts\start_comfy.ps1', '-SmartMemory' `
        -RedirectStandardOutput "$logs\comfy_$tag.out.log" -RedirectStandardError "$logs\comfy_$tag.err.log" -WindowStyle Hidden | Out-Null
    for ($i = 0; $i -lt 150; $i++) { if (Test-Comfy) { Log "ComfyUI ($tag) ready"; return } ; Start-Sleep 2 }
    Log "ComfyUI ($tag) 未啟動，停止"; exit 1
}
# 子程序關閉 ComfyUI（避免 Select-Object -First 中斷本腳本的管線）
function Stop-Comfy { if (Test-Comfy) { Start-Process powershell -ArgumentList '-ExecutionPolicy', 'Bypass', '-File', 'C:\Lumen\app\scripts\stop_comfy.ps1' -Wait -WindowStyle Hidden } }
function Generate($scale) {
    Step $comfy @($m5, 'preflight', '--run', $Run)
    Start-Comfy "${scale}_generate"
    Step $comfy @('scripts\m1_generate.py', '--config', $cfg, '--run', $Run, '--scale', $scale)
    Stop-Comfy
}

if (Test-Comfy) { Log 'ComfyUI 仍在執行；請先執行 stop_comfy.ps1，停止'; exit 2 }
Step $comfy @($m5, 'prepare', '--run', $Run)
Log '=== 冒煙 3 張'
Step $comfy @($m5, 'dry-run', '--run', $Run, '--scale', 'smoke')
Generate 'smoke'
Step $qc @($m5, 'score', '--run', $Run)
Step $comfy @($m5, 'check-smoke', '--run', $Run)
Log '=== 冒煙通過，正式 48 張'
Step $comfy @($m5, 'dry-run', '--run', $Run, '--scale', 'full')
Generate 'full'
Step $qc @($m5, 'score', '--run', $Run)
Step $comfy @($m5, 'compare', '--run', $Run)
Step $qc @($m5, 'blind-build', '--run', $Run)
Log '全部完成：評分、並排圖與盲測頁已產生，等待盲測（伺服器未啟動）'
exit 0
