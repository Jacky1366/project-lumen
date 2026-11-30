# 評估基準（scripts\lumen\bench.py，#6）的獨立程序執行器：啟動 ComfyUI → 生成 → 關閉 → CPU 量測 → 匯入 lumen.db → 計分板
# 用法（以 Start-Process 啟動，log 寫到該 run 的 logs\）：
#   Start-Process powershell -ArgumentList '-ExecutionPolicy','Bypass','-File','C:\Lumen\app\scripts\run_bench.ps1','-Model','v02','-Scale','smoke' `
#     -RedirectStandardOutput <run>\logs\bench_v02_smoke.out.log -RedirectStandardError <run>\logs\bench_v02_smoke.err.log -WindowStyle Hidden
param(
    [Parameter(Mandatory = $true)][string]$Model,
    [ValidateSet('smoke', 'full')][string]$Scale = 'smoke',
    [Parameter(Mandatory = $true)][string]$Logs
)
$ErrorActionPreference = 'Stop'
Set-Location C:\Lumen\app
$env:TMP = 'C:\Lumen\tmp'; $env:TEMP = 'C:\Lumen\tmp'
$stage = 'scripts\lumen\bench.py'
try { Invoke-RestMethod http://127.0.0.1:8188/system_stats -TimeoutSec 2 | Out-Null; Write-Output 'ComfyUI 已在執行（不是本程序啟動的），停止'; exit 2 } catch {}
Start-Process powershell -ArgumentList '-ExecutionPolicy', 'Bypass', '-File', 'C:\Lumen\app\scripts\start_comfy.ps1', '-SmartMemory' -RedirectStandardOutput "$Logs\comfy_bench_${Model}_$Scale.out.log" -RedirectStandardError "$Logs\comfy_bench_${Model}_$Scale.err.log" -WindowStyle Hidden | Out-Null
$ready = $false
for ($i = 0; $i -lt 150; $i++) { try { Invoke-RestMethod http://127.0.0.1:8188/system_stats -TimeoutSec 2 | Out-Null; $ready = $true; break } catch { Start-Sleep 2 } }
if (-not $ready) { Write-Output 'ComfyUI 未啟動'; exit 1 }
& C:\Lumen\envs\comfy\Scripts\python.exe -X utf8 $stage generate --model $Model --scale $Scale
$rc = $LASTEXITCODE
& powershell -ExecutionPolicy Bypass -File C:\Lumen\app\scripts\stop_comfy.ps1 | Select-Object -First 4
if ($rc) { Write-Output "生成失敗（$rc），停止"; exit $rc }
& C:\Lumen\envs\qc\Scripts\python.exe -X utf8 $stage score --model $Model --scale $Scale
if ($LASTEXITCODE) { Write-Output "量測失敗（$LASTEXITCODE），停止"; exit $LASTEXITCODE }
& C:\Lumen\envs\qc\Scripts\python.exe -X utf8 $stage import --model $Model --scale $Scale
if ($LASTEXITCODE) { Write-Output "匯入失敗（$LASTEXITCODE），停止"; exit $LASTEXITCODE }
# 每輪自動報告：計分板（L:\LumenData\analysis\scoreboard\）
& C:\Lumen\envs\qc\Scripts\python.exe -X utf8 scripts\lumen\scoreboard.py build
exit $LASTEXITCODE
