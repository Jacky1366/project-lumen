# 階段 5（訓練）的獨立程序執行器：文字條件比對（不通過就不訓練）→ 產生訓練設定 → AI Toolkit 訓練
# 文字編碼器依序載入：ComfyUI 版 → AI Toolkit 版（不同時佔用 VRAM）；ComfyUI 伺服器必須已關閉
# 用法（以 Start-Process 啟動，log 寫到該 run 的 logs\）：
#   Start-Process powershell -ArgumentList '-ExecutionPolicy','Bypass','-File','C:\Lumen\app\scripts\run_stage5.ps1','-Run','20261020_smoke002' `
#     -RedirectStandardOutput <run>\logs\stage5.out.log -RedirectStandardError <run>\logs\stage5.err.log -WindowStyle Hidden
param(
    [Parameter(Mandatory = $true)][string]$Run,
    [string]$Character = 'luna',
    [string]$Scale = 'smoke'
)
$ErrorActionPreference = 'Stop'
Set-Location C:\Lumen\app
. "$PSScriptRoot\load_env.ps1"
$env:TMP = 'C:\Lumen\tmp'; $env:TEMP = 'C:\Lumen\tmp'
$qc = 'C:\Lumen\envs\qc\Scripts\python.exe'
$comfy = 'C:\Lumen\envs\comfy\Scripts\python.exe'
$train = 'C:\Lumen\envs\train\Scripts\python.exe'
$check = 'scripts\lumen\check_text_cond.py'
function Step($py, [string[]]$a) {
    Write-Output ">> $($a -join ' ')"
    & $py -X utf8 @a
    if ($LASTEXITCODE) { Write-Output "失敗（$LASTEXITCODE），停止"; exit $LASTEXITCODE }
}
try { Invoke-RestMethod http://127.0.0.1:8188/system_stats -TimeoutSec 2 | Out-Null; Write-Output 'ComfyUI 仍在執行，停止'; exit 2 } catch {}
Step $qc @($check, 'prepare', '--character', $Character, '--run', $Run)
Step $comfy @($check, 'comfy', '--character', $Character, '--run', $Run)
Step $train @($check, 'aitk', '--character', $Character, '--run', $Run, '--tag', 'after')
Step $qc @($check, 'compare', '--character', $Character, '--run', $Run, '--tag', 'after')
Step $train @('scripts\lumen\s5_train.py', 'prepare', '--character', $Character, '--run', $Run, '--scale', $Scale)
Step $train @('scripts\lumen\s5_train.py', 'train', '--character', $Character, '--run', $Run)
exit 0
