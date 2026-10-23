# 妝容評估測試（M5，Jacky 2026-10-23；不訓練、不盲測）的獨立程序執行器：
#   生成前檢查（不足等 5 分鐘再查，最多 3 次）→ 啟動 ComfyUI → eval_lora generate --set makeup_test → 關閉 ComfyUI
#   → eval_lora score → makeup_report.py → C 槽檢查（含 C:\Stable Diffusion；m5_pony c-check，基準沿用 m5_pony run001）
# 用法：
#   powershell -ExecutionPolicy Bypass -File C:\Lumen\app\scripts\run_makeup_test.ps1
param(
    [string]$Run = '20261021_v0full001',
    [string]$PonyRun = '20261023_run002',
    [switch]$Inner
)
$ErrorActionPreference = 'Stop'
$logs = "L:\LumenData\characters\luna\runs\$Run\logs"
if (-not $Inner) {
    $out = "$logs\makeup_test_$(Get-Date -Format yyyyMMdd_HHmmss)"
    $p = Start-Process powershell -ArgumentList @('-ExecutionPolicy', 'Bypass', '-File', $PSCommandPath, '-Run', $Run, '-PonyRun', $PonyRun, '-Inner') `
        -RedirectStandardOutput "$out.out.log" -RedirectStandardError "$out.err.log" -WindowStyle Hidden -PassThru
    Write-Output "已啟動妝容評估測試（PID $($p.Id)）；log：$out.out.log"
    exit 0
}
Set-Location C:\Lumen\app
$env:TMP = 'C:\Lumen\tmp'; $env:TEMP = 'C:\Lumen\tmp'
$qc = 'C:\Lumen\envs\qc\Scripts\python.exe'
$comfy = 'C:\Lumen\envs\comfy\Scripts\python.exe'
$ev = 'scripts\lumen\eval_lora.py'
function Log($msg) { Write-Output "[$(Get-Date -Format s)] $msg" }
function CCheck($tag) { & $qc -X utf8 scripts\lumen\m5_pony.py c-check --run $PonyRun --tag $tag }
try { Invoke-RestMethod http://127.0.0.1:8188/system_stats -TimeoutSec 2 | Out-Null; Log 'ComfyUI 已在執行（不是本程序啟動的），停止'; exit 2 } catch {}
Log '>> 生成前檢查'
& $comfy -X utf8 scripts\lumen\m5_pony.py preflight --run $PonyRun
if ($LASTEXITCODE) { Log 'VRAM／RAM 重試後仍不足，停止'; exit 3 }
Start-Process powershell -ArgumentList '-ExecutionPolicy', 'Bypass', '-File', 'C:\Lumen\app\scripts\start_comfy.ps1', '-SmartMemory' `
    -RedirectStandardOutput "$logs\comfy_eval_makeup_test.out.log" -RedirectStandardError "$logs\comfy_eval_makeup_test.err.log" -WindowStyle Hidden | Out-Null
$ready = $false
for ($i = 0; $i -lt 150; $i++) { try { Invoke-RestMethod http://127.0.0.1:8188/system_stats -TimeoutSec 2 | Out-Null; $ready = $true; break } catch { Start-Sleep 2 } }
if (-not $ready) { Log 'ComfyUI 未啟動，停止'; exit 1 }
Log '>> eval_lora generate --set makeup_test'
& $comfy -X utf8 $ev generate --character luna --run $Run --set makeup_test
$rc = $LASTEXITCODE
& powershell -ExecutionPolicy Bypass -File C:\Lumen\app\scripts\stop_comfy.ps1 | Select-Object -First 4
Log 'ComfyUI 已關閉'
if ($rc) { Log "生成失敗（$rc），停止"; CCheck 'makeup_fail'; exit $rc }
Log '>> eval_lora score --set makeup_test'
& $qc -X utf8 $ev score --character luna --run $Run --set makeup_test
$rc = $LASTEXITCODE
if ($rc) { Log "評分有問題（$rc）；仍產生妝容報告" }
& $qc -X utf8 scripts\lumen\makeup_report.py --run $Run
CCheck 'makeup'
Log "妝容評估測試完成（評分結束代碼 $rc）"
exit $rc
