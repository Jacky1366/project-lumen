# 階段 6（評估）的獨立程序執行器：啟動 ComfyUI → 掛／不掛 LoRA 生成測試圖 → 關閉 → CPU 評分與報告
# 用法（以 Start-Process 啟動，log 寫到該 run 的 logs\）：
#   Start-Process powershell -ArgumentList '-ExecutionPolicy','Bypass','-File','C:\Lumen\app\scripts\run_stage6.ps1','-Run','20261020_smoke002' `
#     -RedirectStandardOutput <run>\logs\stage6.out.log -RedirectStandardError <run>\logs\stage6.err.log -WindowStyle Hidden
param(
    [Parameter(Mandatory = $true)][string]$Run,
    [string]$Character = 'luna',
    [string]$Scale = 'smoke'
)
$ErrorActionPreference = 'Stop'
Set-Location C:\Lumen\app
$logs = "L:\LumenData\characters\$Character\runs\$Run\logs"
$stage = 'scripts\lumen\s6_eval.py'
Start-Process powershell -ArgumentList '-ExecutionPolicy', 'Bypass', '-File', 'C:\Lumen\app\scripts\start_comfy.ps1', '-SmartMemory' -RedirectStandardOutput "$logs\comfy_eval.out.log" -RedirectStandardError "$logs\comfy_eval.err.log" -WindowStyle Hidden | Out-Null
$ready = $false
for ($i = 0; $i -lt 150; $i++) { try { Invoke-RestMethod http://127.0.0.1:8188/system_stats -TimeoutSec 2 | Out-Null; $ready = $true; break } catch { Start-Sleep 2 } }
if (-not $ready) { Write-Output 'ComfyUI 未啟動'; exit 1 }
& C:\Lumen\envs\comfy\Scripts\python.exe -X utf8 $stage generate --character $Character --run $Run --scale $Scale
$rc = $LASTEXITCODE
& powershell -ExecutionPolicy Bypass -File C:\Lumen\app\scripts\stop_comfy.ps1 | Select-Object -First 4
if ($rc) { exit $rc }
& C:\Lumen\envs\qc\Scripts\python.exe -X utf8 $stage score --character $Character --run $Run --scale $Scale
exit $LASTEXITCODE
