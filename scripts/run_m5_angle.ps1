# m5_angle 可行性實驗（Jacky 2026-10-24；scripts\lumen\m5_angle.py）的獨立程序執行器：
#   冒煙：生成前檢查 → 啟動 ComfyUI → generate --scope smoke → 關閉 ComfyUI → score → check-smoke（不通過就停止）
#   正式：生成前檢查 → 啟動 ComfyUI → generate --scope full（補其餘 22 張）→ 關閉 ComfyUI → score → compare → blind-build
#   → C 槽檢查（含 C:\Stable Diffusion；m5_pony c-check，基準沿用 m5_pony run001）。盲測伺服器另外啟動
# 監看（以程序是否結束為準）：logs\m5_angle_<時間>.launch.json、.exit.json；watch_job.py --launch <launch.json> --once
# 用法：
#   powershell -ExecutionPolicy Bypass -File C:\Lumen\app\scripts\run_m5_angle.ps1
param(
    [string]$PonyRun = '20261023_run002',
    [string]$LogBase,   # 內部使用
    [switch]$Inner
)
$ErrorActionPreference = 'Stop'
$rd = 'L:\LumenData\experiments\m5_angle\20261024_run001'
$logs = "$rd\logs"

function Write-JsonFile($path, $obj) {
    [IO.File]::WriteAllText($path, ($obj | ConvertTo-Json -Depth 4), (New-Object Text.UTF8Encoding $false))
}

function Get-Tail($path, $n) {
    if (-not (Test-Path $path)) { return @() }
    $fs = [IO.File]::Open($path, 'Open', 'Read', 'ReadWrite')
    try { $lines = (New-Object IO.StreamReader($fs, [Text.Encoding]::UTF8)).ReadToEnd() -split "`r?`n" } finally { $fs.Close() }
    return @($lines | Where-Object { $_ -ne '' } | Select-Object -Last $n)
}

if (-not $Inner) {
    New-Item -ItemType Directory -Force $logs | Out-Null
    $out = "$logs\m5_angle_$(Get-Date -Format yyyyMMdd_HHmmss)"
    $p = Start-Process powershell -ArgumentList @('-ExecutionPolicy', 'Bypass', '-File', $PSCommandPath, '-PonyRun', $PonyRun,
        '-LogBase', $out, '-Inner') -RedirectStandardOutput "$out.out.log" -RedirectStandardError "$out.err.log" -WindowStyle Hidden -PassThru
    Write-JsonFile "$out.launch.json" ([ordered]@{ job = 'm5_angle'; pid = $p.Id; started_at = (Get-Date -Format o);
        out_log = "$out.out.log"; err_log = "$out.err.log"; exit_file = "$out.exit.json" })
    Write-Output "已啟動 m5_angle（PID $($p.Id)）；監看：C:\Lumen\envs\qc\Scripts\python.exe -X utf8 scripts\lumen\watch_job.py --launch $out.launch.json --once"
    exit 0
}

Set-Location C:\Lumen\app
$env:TMP = 'C:\Lumen\tmp'; $env:TEMP = 'C:\Lumen\tmp'
$qc = 'C:\Lumen\envs\qc\Scripts\python.exe'
$comfy = 'C:\Lumen\envs\comfy\Scripts\python.exe'
$ma = 'scripts\lumen\m5_angle.py'
function Log($msg) { Write-Output "[$(Get-Date -Format s)] $msg" }
function ComfyAlive { try { Invoke-RestMethod http://127.0.0.1:8188/system_stats -TimeoutSec 2 | Out-Null; return $true } catch { return $false } }
function Step($py, $argv, $what) {
    Log ">> $what"
    & $py -X utf8 @argv
    if ($LASTEXITCODE) { throw "$what 失敗（結束代碼 $LASTEXITCODE）" }
}
function Generate($scope) {
    Step $comfy @($ma, 'preflight') '生成前檢查'
    Start-Process powershell -ArgumentList '-ExecutionPolicy', 'Bypass', '-File', 'C:\Lumen\app\scripts\start_comfy.ps1', '-SmartMemory' `
        -RedirectStandardOutput "$logs\comfy_$scope.out.log" -RedirectStandardError "$logs\comfy_$scope.err.log" -WindowStyle Hidden | Out-Null
    $ready = $false
    for ($i = 0; $i -lt 150; $i++) { if (ComfyAlive) { $ready = $true; break }; Start-Sleep 2 }
    if (-not $ready) { throw 'ComfyUI 未啟動' }
    Log 'ComfyUI 已啟動'
    try { Step $comfy @($ma, 'generate', '--scope', $scope) "generate --scope $scope" }
    finally {
        & powershell -ExecutionPolicy Bypass -File C:\Lumen\app\scripts\stop_comfy.ps1 | Select-Object -First 4
        Log 'ComfyUI 已關閉'
    }
}

$rc = 0; $errText = $null
try {
    if (ComfyAlive) { throw 'ComfyUI 已在執行（不是本程序啟動的）' }
    Generate 'smoke'
    Step $qc @($ma, 'score') 'score（冒煙）'
    Step $qc @($ma, 'check-smoke') '冒煙檢查'
    Log '冒煙通過 → 正式'
    Generate 'full'
    Step $qc @($ma, 'score') 'score（24 張）'
    Step $qc @($ma, 'compare') '並排圖'
    Step $qc @($ma, 'blind-build') '盲測頁'
    Step $qc @('scripts\lumen\m5_pony.py', 'c-check', '--run', $PonyRun, '--tag', 'm5_angle') 'C 槽檢查'
    Log 'm5_angle 完成'
} catch {
    $errText = "$_"
    $rc = 1
    Log "停止：$errText"
    try { & $qc -X utf8 scripts\lumen\m5_pony.py c-check --run $PonyRun --tag m5_angle_fail } catch {}
} finally {
    Write-JsonFile "$LogBase.exit.json" ([ordered]@{ status = $(if ($rc -eq 0) { 'success' } else { 'failed' }); exit_code = $rc;
        finished_at = (Get-Date -Format o); error = $errText;
        out_tail = (Get-Tail "$LogBase.out.log" 20); err_tail = (Get-Tail "$LogBase.err.log" 20) })
}
exit $rc
