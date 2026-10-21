# 階段 2（生成）的獨立程序執行器：擴寫 → 重啟 ComfyUI（清掉 upsampler 留在 RAM 的權重）→ 生成 → 彙整
# 用法（以 Start-Process 啟動，log 寫到該 run 的 logs\）：
#   Start-Process powershell -ArgumentList '-ExecutionPolicy','Bypass','-File','C:\Lumen\app\scripts\run_stage2.ps1','-Run','20261021_smoke001' `
#     -RedirectStandardOutput <run>\logs\stage2.out.log -RedirectStandardError <run>\logs\stage2.err.log -WindowStyle Hidden
param(
    [Parameter(Mandatory = $true)][string]$Run,
    [string]$Character = 'luna'
)
$ErrorActionPreference = 'Stop'
Set-Location C:\Lumen\app
$py = 'C:\Lumen\envs\comfy\Scripts\python.exe'
$logs = "L:\LumenData\characters\$Character\runs\$Run\logs"
$stage = 'scripts\lumen\s2_generate.py'
function Start-Comfy($tag) {
    Start-Process powershell -ArgumentList '-ExecutionPolicy', 'Bypass', '-File', 'C:\Lumen\app\scripts\start_comfy.ps1', '-SmartMemory' -RedirectStandardOutput "$logs\comfy_$tag.out.log" -RedirectStandardError "$logs\comfy_$tag.err.log" -WindowStyle Hidden | Out-Null
    for ($i = 0; $i -lt 150; $i++) { try { Invoke-RestMethod http://127.0.0.1:8188/system_stats -TimeoutSec 2 | Out-Null; Write-Output "ComfyUI ($tag) ready"; return } catch { Start-Sleep 2 } }
    throw "ComfyUI ($tag) 未啟動"
}
function Stop-Comfy { & powershell -ExecutionPolicy Bypass -File C:\Lumen\app\scripts\stop_comfy.ps1 | Select-Object -First 4 }

Start-Comfy 'upsample'
& $py -X utf8 $stage upsample --character $Character --run $Run
$rc = $LASTEXITCODE
Stop-Comfy
if ($rc) { exit $rc }
Start-Comfy 'generate'
& $py -X utf8 $stage generate --character $Character --run $Run
$rc = $LASTEXITCODE
Stop-Comfy
if ($rc) { exit $rc }
& $py -X utf8 $stage summary --character $Character --run $Run
exit $LASTEXITCODE
