# m5_pony 第二段：停止 ComfyUI → 生成前檢查 → forge_data → 啟動 Forge（API）→ 大量生成（正面 150、側臉 50）→ 停止 Forge
#   → 評分與篩選 → 候選盲測頁（不啟動伺服器）→ C 槽檢查（基準沿用 bulk.baseline_run）
# 本腳本會以 Start-Process 另開獨立程序執行（隱藏視窗），log 寫到 L:\LumenData\experiments\m5_pony\<run>\logs\
# 中斷後重跑會跳過已生成的圖（bulk-gen 可續跑）。
# 用法：
#   powershell -ExecutionPolicy Bypass -File C:\Lumen\app\scripts\run_m5_pony_bulk.ps1 -Run 20261023_run002
param(
    [Parameter(Mandatory = $true)][string]$Run,
    [switch]$Inner
)
$ErrorActionPreference = 'Stop'
$rd = "L:\LumenData\experiments\m5_pony\$Run"
$logs = "$rd\logs"
if (-not $Inner) {
    New-Item -ItemType Directory -Force $logs | Out-Null
    $out = "$logs\bulk_$(Get-Date -Format yyyyMMdd_HHmmss)"
    $p = Start-Process powershell -ArgumentList @('-ExecutionPolicy', 'Bypass', '-File', $PSCommandPath, '-Run', $Run, '-Inner') `
        -RedirectStandardOutput "$out.out.log" -RedirectStandardError "$out.err.log" -WindowStyle Hidden -PassThru
    Write-Output "已啟動 m5_pony 大量生成（PID $($p.Id)）；log：$out.out.log"
    exit 0
}
Set-Location C:\Lumen\app
$env:TMP = 'C:\Lumen\tmp'; $env:TEMP = 'C:\Lumen\tmp'
$qc = 'C:\Lumen\envs\qc\Scripts\python.exe'        # 評分、盲測頁、C 槽檢查
$comfy = 'C:\Lumen\envs\comfy\Scripts\python.exe'  # 生成前檢查、Forge API（psutil、requests）
$m5 = 'scripts\lumen\m5_pony.py'
function Log($msg) { Write-Output "[$(Get-Date -Format s)] $msg" }
function Test-Forge { try { Invoke-RestMethod http://127.0.0.1:7861/sdapi/v1/sd-models -TimeoutSec 5 | Out-Null; $true } catch { $false } }
function Stop-Forge { Start-Process powershell -ArgumentList '-ExecutionPolicy', 'Bypass', '-File', 'C:\Lumen\app\scripts\stop_forge.ps1' -Wait -WindowStyle Hidden }
function Step($py, [string[]]$a) {
    Log ">> $($a -join ' ')"
    & $py -X utf8 @a
    if ($LASTEXITCODE) { Log "失敗（結束代碼 $LASTEXITCODE），停止"; Stop-Forge; & $qc -X utf8 $m5 c-check --run $Run --tag bulk_fail; exit $LASTEXITCODE }
}
# ComfyUI 與 Forge 不可同時佔用顯存
try { Invoke-RestMethod http://127.0.0.1:8188/system_stats -TimeoutSec 2 | Out-Null
      Log 'ComfyUI 執行中，先停止'
      Start-Process powershell -ArgumentList '-ExecutionPolicy', 'Bypass', '-File', 'C:\Lumen\app\scripts\stop_comfy.ps1' -Wait -WindowStyle Hidden } catch {}
if (Test-Forge) { Log 'Forge 已在執行（不是本程序啟動的），停止'; exit 2 }
Step $comfy @($m5, 'preflight', '--run', $Run)
Step $comfy @($m5, 'forge-prep', '--run', $Run)
Start-Process powershell -ArgumentList '-ExecutionPolicy', 'Bypass', '-File', 'C:\Lumen\app\scripts\start_forge.ps1', '-DataDir', "$rd\forge_data" `
    -RedirectStandardOutput "$logs\forge.out.log" -RedirectStandardError "$logs\forge.err.log" -WindowStyle Hidden | Out-Null
$t0 = Get-Date
$ready = $false
for ($i = 0; $i -lt 300; $i++) { if (Test-Forge) { $ready = $true; break }; Start-Sleep 2 }
if (-not $ready) { Log 'Forge 未啟動（600 秒），停止'; Stop-Forge; exit 1 }
Log "Forge API 可用（啟動 $([int]((Get-Date) - $t0).TotalSeconds) 秒）"
$t1 = Get-Date
Step $comfy @($m5, 'bulk-gen', '--run', $Run)
Log "大量生成完成（$([int]((Get-Date) - $t1).TotalMinutes) 分鐘）"
Stop-Forge
Log 'Forge 已停止'
Step $qc @($m5, 'bulk-score', '--run', $Run)
Step $qc @($m5, 'bulk-blind', '--run', $Run)
Step $qc @($m5, 'c-check', '--run', $Run, '--tag', 'bulk')
Log '第二段（三）完成'
exit 0
