# m3b 實驗執行器（docs/m3b-plan.md）：冒煙 3 張 → 確認 → 正式 124 張 → 評分 → 盲測頁 → 報告（待盲測），任何一步失敗就停止
# 每個規模：擴寫 → 重啟 ComfyUI（清掉 upsampler 留在 RAM 的權重）→ 生成 → 關閉 ComfyUI → 評分（CPU）
# 本腳本會以 Start-Process 另開獨立程序執行（隱藏視窗），log 寫到 L:\LumenData\experiments\m3b\<run>\logs\
# 用法：
#   powershell -ExecutionPolicy Bypass -File C:\Lumen\app\scripts\run_m3b.ps1 -Run 20261022_run001
param(
    [Parameter(Mandatory = $true)][string]$Run,
    [switch]$Inner   # 內部使用：已在獨立程序中
)
$ErrorActionPreference = 'Stop'
$logs = "L:\LumenData\experiments\m3b\$Run\logs"

if (-not $Inner) {
    if (-not (Test-Path 'L:\LumenData')) { throw 'L:\LumenData 不存在，請確認 USB 已接上且代號為 L:' }
    New-Item -ItemType Directory -Force $logs | Out-Null
    $out = "$logs\m3b_$(Get-Date -Format yyyyMMdd_HHmmss)"
    $p = Start-Process powershell -ArgumentList @('-ExecutionPolicy', 'Bypass', '-File', $PSCommandPath, '-Run', $Run, '-Inner') `
        -RedirectStandardOutput "$out.out.log" -RedirectStandardError "$out.err.log" -WindowStyle Hidden -PassThru
    Write-Output "已啟動 m3b（PID $($p.Id)）；進度：Get-Content $out.out.log -Wait -Encoding UTF8"
    exit 0
}

Set-Location C:\Lumen\app
. "$PSScriptRoot\load_env.ps1"
$env:TMP = 'C:\Lumen\tmp'; $env:TEMP = 'C:\Lumen\tmp'
$comfy = 'C:\Lumen\envs\comfy\Scripts\python.exe'
$qc = 'C:\Lumen\envs\qc\Scripts\python.exe'
$cfg = 'configs\m3b\experiment.yaml'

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
function Stop-Comfy { if (Test-Comfy) { & powershell -ExecutionPolicy Bypass -File C:\Lumen\app\scripts\stop_comfy.ps1 | Select-Object -First 4 } }
function Phase($scale) {
    Log "=== $scale：擴寫"
    Start-Comfy "${scale}_upsample"
    Step $comfy @('scripts\m1_upsample.py', '--config', $cfg, '--run', $Run, '--scale', $scale)
    Stop-Comfy
    Log "=== $scale：生成（重啟 ComfyUI）"
    Start-Comfy "${scale}_generate"
    Step $comfy @('scripts\m1_generate.py', '--config', $cfg, '--run', $Run, '--scale', $scale)
    Stop-Comfy
    Log "=== $scale：評分"
    Step $qc @('scripts\m1_score.py', '--config', $cfg, '--run', $Run)
}

if (Test-Comfy) { Log 'ComfyUI 仍在執行；請先執行 stop_comfy.ps1，停止'; exit 2 }
Phase 'smoke'
Step $comfy @('scripts\m3b_report.py', 'check-smoke', '--config', $cfg, '--run', $Run)
Phase 'full'
Step $qc @('scripts\m1_blind_page.py', 'build', '--config', $cfg, '--run', $Run)
Step $qc @('scripts\m3b_report.py', 'report', '--config', $cfg, '--run', $Run)
Log '全部完成：評分與盲測頁已產生，等待盲測'
exit 0
