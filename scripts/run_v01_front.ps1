# v01_front 試點（configs\v01_front\experiment.yaml；scripts\lumen\v01_front.py）的獨立程序執行器：
#   prepare → 生成前檢查 → ComfyUI → RAJ 擴寫 → 關閉 ComfyUI（清掉 upsampler，規則 5）
#   → dry-run（冒煙）→ 冒煙 3 張（生成 → 評分 → check-smoke；不通過就停止）
#   → dry-run（正式）→ 正式 48 張 → 評分 → 並排圖 → 盲測頁 → C 槽檢查（含 C:\Stable Diffusion；m5_pony c-check）
#   盲測伺服器另外啟動
# 監看（以程序是否結束為準）：logs\v01_front_<時間>.launch.json、.exit.json；watch_job.py --launch <launch.json> --once
# 用法：
#   powershell -ExecutionPolicy Bypass -File C:\Lumen\app\scripts\run_v01_front.ps1
param(
    [string]$Run = '20261025_run001',
    [string]$PonyRun = '20261023_run002',   # C 槽檢查的基準（同 m5_angle）
    [string]$LogBase,   # 內部使用
    [switch]$Inner
)
$ErrorActionPreference = 'Stop'
$rd = "L:\LumenData\experiments\v01_front\$Run"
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
    if (-not (Test-Path 'L:\LumenData')) { throw 'L:\LumenData 不存在，請確認 USB 已接上且代號為 L:' }
    New-Item -ItemType Directory -Force $logs | Out-Null
    $out = "$logs\v01_front_$(Get-Date -Format yyyyMMdd_HHmmss)"
    $p = Start-Process powershell -ArgumentList @('-ExecutionPolicy', 'Bypass', '-File', $PSCommandPath, '-Run', $Run,
        '-PonyRun', $PonyRun, '-LogBase', $out, '-Inner') -RedirectStandardOutput "$out.out.log" -RedirectStandardError "$out.err.log" -WindowStyle Hidden -PassThru
    Write-JsonFile "$out.launch.json" ([ordered]@{ job = 'v01_front'; pid = $p.Id; started_at = (Get-Date -Format o);
        out_log = "$out.out.log"; err_log = "$out.err.log"; exit_file = "$out.exit.json" })
    Write-Output "已啟動 v01_front（PID $($p.Id)）；監看：C:\Lumen\envs\qc\Scripts\python.exe -X utf8 scripts\lumen\watch_job.py --launch $out.launch.json --once"
    exit 0
}

Set-Location C:\Lumen\app
. "$PSScriptRoot\load_env.ps1"
$env:TMP = 'C:\Lumen\tmp'; $env:TEMP = 'C:\Lumen\tmp'
$qc = 'C:\Lumen\envs\qc\Scripts\python.exe'
$comfy = 'C:\Lumen\envs\comfy\Scripts\python.exe'
$cfg = 'configs\v01_front\experiment.yaml'
$vf = 'scripts\lumen\v01_front.py'
function Log($msg) { Write-Output "[$(Get-Date -Format s)] $msg" }
function ComfyAlive { try { Invoke-RestMethod http://127.0.0.1:8188/system_stats -TimeoutSec 2 | Out-Null; return $true } catch { return $false } }
function Step($py, $argv, $what) {
    Log ">> $what"
    & $py -X utf8 @argv
    if ($LASTEXITCODE) { throw "$what failed (exit $LASTEXITCODE)" }
}
function WithComfy($tag, [scriptblock]$body) {
    Step $comfy @($vf, 'preflight', '--run', $Run) "preflight ($tag)"
    Start-Process powershell -ArgumentList '-ExecutionPolicy', 'Bypass', '-File', 'C:\Lumen\app\scripts\start_comfy.ps1', '-SmartMemory' `
        -RedirectStandardOutput "$logs\comfy_$tag.out.log" -RedirectStandardError "$logs\comfy_$tag.err.log" -WindowStyle Hidden | Out-Null
    $ready = $false
    for ($i = 0; $i -lt 150; $i++) { if (ComfyAlive) { $ready = $true; break }; Start-Sleep 2 }
    if (-not $ready) { throw "ComfyUI ($tag) did not start" }
    Log "ComfyUI ($tag) ready"
    try { & $body }
    finally {
        Start-Process powershell -ArgumentList '-ExecutionPolicy', 'Bypass', '-File', 'C:\Lumen\app\scripts\stop_comfy.ps1' -Wait -WindowStyle Hidden
        Log "ComfyUI ($tag) stopped"
    }
}

$rc = 0; $errText = $null
try {
    if (ComfyAlive) { throw 'ComfyUI is already running (not started by this job)' }
    Step $comfy @($vf, 'prepare', '--run', $Run) 'prepare'
    WithComfy 'upsample' { Step $comfy @($vf, 'upsample', '--run', $Run) 'upsample RAJ' }
    Log '=== smoke (3 images)'
    Step $comfy @($vf, 'dry-run', '--run', $Run, '--scale', 'smoke') 'dry-run smoke'
    WithComfy 'smoke' { Step $comfy @('scripts\m1_generate.py', '--config', $cfg, '--run', $Run, '--scale', 'smoke') 'generate smoke' }
    Step $qc @($vf, 'score', '--run', $Run) 'score (smoke)'
    Step $comfy @($vf, 'check-smoke', '--run', $Run) 'check-smoke'
    Log '=== smoke passed -> full (48 images)'
    Step $comfy @($vf, 'dry-run', '--run', $Run, '--scale', 'full') 'dry-run full'
    WithComfy 'full' { Step $comfy @('scripts\m1_generate.py', '--config', $cfg, '--run', $Run, '--scale', 'full') 'generate full' }
    Step $qc @($vf, 'score', '--run', $Run) 'score (48)'
    Step $comfy @($vf, 'compare', '--run', $Run) 'compare'
    Step $qc @($vf, 'blind-build', '--run', $Run) 'blind-build'
    Step $qc @('scripts\lumen\m5_pony.py', 'c-check', '--run', $PonyRun, '--tag', 'v01_front') 'C drive check'
    Log 'v01_front done'
} catch {
    $errText = "$_"
    $rc = 1
    Log "STOP: $errText"
    try { & $qc -X utf8 scripts\lumen\m5_pony.py c-check --run $PonyRun --tag v01_front_fail } catch {}
} finally {
    Write-JsonFile "$LogBase.exit.json" ([ordered]@{ status = $(if ($rc -eq 0) { 'success' } else { 'failed' }); exit_code = $rc;
        finished_at = (Get-Date -Format o); error = $errText;
        out_tail = (Get-Tail "$LogBase.out.log" 20); err_tail = (Get-Tail "$LogBase.err.log" 20) })
}
exit $rc
