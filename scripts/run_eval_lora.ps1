# 多 checkpoint LoRA 評估（scripts\lumen\eval_lora.py）的獨立程序執行器：啟動 ComfyUI → 生成 → 關閉 → CPU 評分
# 用法（以 Start-Process 啟動，log 寫到該 run 的 logs\）：
#   Start-Process powershell -ArgumentList '-ExecutionPolicy','Bypass','-File','C:\Lumen\app\scripts\run_eval_lora.ps1','-Run','20261021_v0full001','-Set','v0_smoke' `
#     -RedirectStandardOutput <run>\logs\eval_v0_smoke.out.log -RedirectStandardError <run>\logs\eval_v0_smoke.err.log -WindowStyle Hidden
param(
    [Parameter(Mandatory = $true)][string]$Run,
    [Parameter(Mandatory = $true)][string]$Set,
    [string]$Character = 'luna',
    [ValidateSet('error', 'warn')][string]$SeenCheck = 'error'   # eval_lora.py --seen-check（warn 只在明確指定時用）
)
$ErrorActionPreference = 'Stop'
Set-Location C:\Lumen\app
$env:TMP = 'C:\Lumen\tmp'; $env:TEMP = 'C:\Lumen\tmp'
$logs = "L:\LumenData\characters\$Character\runs\$Run\logs"
$stage = 'scripts\lumen\eval_lora.py'
try { Invoke-RestMethod http://127.0.0.1:8188/system_stats -TimeoutSec 2 | Out-Null; Write-Output 'ComfyUI 已在執行（不是本程序啟動的），停止'; exit 2 } catch {}
Start-Process powershell -ArgumentList '-ExecutionPolicy', 'Bypass', '-File', 'C:\Lumen\app\scripts\start_comfy.ps1', '-SmartMemory' -RedirectStandardOutput "$logs\comfy_eval_$Set.out.log" -RedirectStandardError "$logs\comfy_eval_$Set.err.log" -WindowStyle Hidden | Out-Null
$ready = $false
for ($i = 0; $i -lt 150; $i++) { try { Invoke-RestMethod http://127.0.0.1:8188/system_stats -TimeoutSec 2 | Out-Null; $ready = $true; break } catch { Start-Sleep 2 } }
if (-not $ready) { Write-Output 'ComfyUI 未啟動'; exit 1 }
& C:\Lumen\envs\comfy\Scripts\python.exe -X utf8 $stage generate --character $Character --run $Run --set $Set --seen-check $SeenCheck
$rc = $LASTEXITCODE
& powershell -ExecutionPolicy Bypass -File C:\Lumen\app\scripts\stop_comfy.ps1 | Select-Object -First 4
if ($rc) { Write-Output "生成失敗（$rc），停止"; exit $rc }
& C:\Lumen\envs\qc\Scripts\python.exe -X utf8 $stage score --character $Character --run $Run --set $Set --seen-check $SeenCheck
exit $LASTEXITCODE
