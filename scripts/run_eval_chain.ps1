# 冒煙 → 通過條件 → 正式：依序執行兩個評估組（scripts\lumen\eval_lora.py），冒煙不通過就停止
# 每個評估組各用一個子程序跑 run_eval_lora.ps1（-File），避免外層管線被內部的 Select-Object -First 中斷
# 用法（以 Start-Process 啟動，log 寫到該 run 的 logs\）：
#   Start-Process powershell -ArgumentList '-ExecutionPolicy','Bypass','-File','C:\Lumen\app\scripts\run_eval_chain.ps1','-Run','20261021_v0full001','-Smoke','v0_diag_d2_smoke','-Full','v0_diag_d2' `
#     -RedirectStandardOutput <run>\logs\eval_chain_v0_diag_d2.out.log -RedirectStandardError <run>\logs\eval_chain_v0_diag_d2.err.log -WindowStyle Hidden
param(
    [Parameter(Mandatory = $true)][string]$Run,
    [Parameter(Mandatory = $true)][string]$Smoke,
    [Parameter(Mandatory = $true)][string]$Full,
    [string]$Character = 'luna',
    [ValidateSet('error', 'warn')][string]$SeenCheck = 'error'   # eval_lora.py --seen-check（warn 只在明確指定時用）
)
Set-Location C:\Lumen\app
$env:TMP = 'C:\Lumen\tmp'; $env:TEMP = 'C:\Lumen\tmp'
$logs = "L:\LumenData\characters\$Character\runs\$Run\logs"
$py = 'C:\Lumen\envs\qc\Scripts\python.exe'

function Invoke-Set($Set) {
    $p = Start-Process powershell -ArgumentList '-ExecutionPolicy', 'Bypass', '-File', 'C:\Lumen\app\scripts\run_eval_lora.ps1', '-Run', $Run, '-Set', $Set, '-Character', $Character, '-SeenCheck', $SeenCheck `
        -RedirectStandardOutput "$logs\eval_$Set.out.log" -RedirectStandardError "$logs\eval_$Set.err.log" -WindowStyle Hidden -Wait -PassThru
    return $p.ExitCode
}

Write-Output "$(Get-Date -Format s) 冒煙 $Smoke"
$rc = Invoke-Set $Smoke
if ($rc) { Write-Output "冒煙生成／評分失敗（$rc），停止"; exit $rc }
& $py -X utf8 scripts\lumen\eval_lora.py smoke-check --character $Character --run $Run --set $Smoke
if ($LASTEXITCODE) { Write-Output '冒煙未通過，停止（不跑正式）'; exit 3 }
Write-Output "$(Get-Date -Format s) 冒煙通過，正式 $Full"
$rc = Invoke-Set $Full
Write-Output "$(Get-Date -Format s) 正式結束（$rc）"
exit $rc
