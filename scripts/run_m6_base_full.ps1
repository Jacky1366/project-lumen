# m6_base run002 step 5: overnight Base candidates for the training pilot (configs\m6_base\run002.yaml full_run).
# Independent process:
#   full-prepare (model from run002 decision; estimate > 10 h -> STOP before creating the run)
#   -> full-dry-run (126 items + unet SHA-256) -> ComfyUI: smoke 3 (3/4 right, profile, 3/4 left; counted in 126)
#   -> full-smoke-check (format, RAM peak <= 30720, C drive, re-estimate from measured seconds) -> C check
#   -> ComfyUI: full 126 (smoke images skipped) -> full-stage2 (126 ok) -> C check
#   -> s3_gate.py (unmodified; v0.1 gate) -> blind.py build (unmodified; selected only, no front) -> C check
# Round 0 only: no refill, no training. The blind server is started separately (blind.py serve).
# Watch (process exit is the signal): <run002>\logs\m6_base_full_<time>.launch.json / .exit.json; watch_job.py --launch <launch.json>
# Usage:
#   powershell -ExecutionPolicy Bypass -File C:\Lumen\app\scripts\run_m6_base_full.ps1 [-Only smoke]
param(
    [string]$Run = '20261108_run002',
    [ValidateSet('all', 'smoke')][string]$Only = 'all',
    [string]$LogBase,   # internal
    [switch]$Inner
)
$ErrorActionPreference = 'Stop'
$rd = "L:\LumenData\experiments\m6_base\$Run"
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
    if (-not (Test-Path 'L:\LumenData')) { throw 'L:\LumenData not found (USB drive L:)' }
    New-Item -ItemType Directory -Force $logs | Out-Null
    $out = "$logs\m6_base_full_$(Get-Date -Format yyyyMMdd_HHmmss)"
    $p = Start-Process powershell -ArgumentList @('-ExecutionPolicy', 'Bypass', '-File', $PSCommandPath, '-Run', $Run, '-Only', $Only,
        '-LogBase', $out, '-Inner') -RedirectStandardOutput "$out.out.log" -RedirectStandardError "$out.err.log" -WindowStyle Hidden -PassThru
    Write-JsonFile "$out.launch.json" ([ordered]@{ job = "m6_base_full_$Only"; pid = $p.Id; started_at = (Get-Date -Format o);
        out_log = "$out.out.log"; err_log = "$out.err.log"; exit_file = "$out.exit.json" })
    Write-Output "started m6_base step 5 ($Only), PID $($p.Id); watch: C:\Lumen\envs\qc\Scripts\python.exe -X utf8 scripts\lumen\watch_job.py --launch $out.launch.json"
    exit 0
}

Set-Location C:\Lumen\app
. "$PSScriptRoot\load_env.ps1"
$env:TMP = 'C:\Lumen\tmp'; $env:TEMP = 'C:\Lumen\tmp'
$qc = 'C:\Lumen\envs\qc\Scripts\python.exe'
$comfy = 'C:\Lumen\envs\comfy\Scripts\python.exe'
$cfg = 'configs\m6_base\run002.yaml'
$mb = 'scripts\lumen\m6_base.py'
function Log($msg) { Write-Output "[$(Get-Date -Format s)] $msg" }
function ComfyAlive { try { Invoke-RestMethod http://127.0.0.1:8188/system_stats -TimeoutSec 2 | Out-Null; return $true } catch { return $false } }
function Step($py, $argv, $what) {
    Log ">> $what"
    & $py -X utf8 @argv
    if ($LASTEXITCODE) { throw "$what failed (exit $LASTEXITCODE)" }
}
function M6($mode, $what, [string[]]$extra = @(), $py = $qc) { Step $py (@($mb, $mode, '--config', $cfg, '--run', $Run) + $extra) $what }
function WithComfy($tag, [scriptblock]$body) {
    M6 'preflight' "preflight ($tag)" @() $comfy
    Start-Process powershell -ArgumentList '-ExecutionPolicy', 'Bypass', '-File', 'C:\Lumen\app\scripts\start_comfy.ps1', '-SmartMemory' `
        -RedirectStandardOutput "$logs\comfy_full_$tag.out.log" -RedirectStandardError "$logs\comfy_full_$tag.err.log" -WindowStyle Hidden | Out-Null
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
    M6 'full-prepare' 'full-prepare (model from decision; estimate)'
    $lrun = (& $qc -X utf8 -c "import json; print(json.load(open(r'$rd\eval\full_run.json', encoding='utf-8'))['run'])").Trim()
    if ($LASTEXITCODE -or -not $lrun) { throw 'cannot read full_run.json' }
    Log "luna run: $lrun"
    M6 'full-dry-run' 'full-dry-run (126 + unet check)' @() $comfy
    Log '=== smoke (3 images)'
    WithComfy 'smoke' { M6 'full-generate' 'generate smoke' @('--scale', 'smoke') $comfy }
    M6 'full-smoke-check' 'full-smoke-check (re-estimate)'
    M6 'full-c-check' 'C drive check (smoke)' @('--tag', 'smoke')
    if ($Only -eq 'smoke') { Log 'smoke only: done'; return }
    Log '=== full (126 images; smoke images skipped)'
    WithComfy 'full' { M6 'full-generate' 'generate full' @('--scale', 'full') $comfy }
    M6 'full-stage2' 'stage 2 summary (126 ok)'
    M6 'full-c-check' 'C drive check (generate)' @('--tag', 'generate')
    Log '=== quality gate (s3_gate.py, unmodified)'
    Step $qc @('scripts\lumen\s3_gate.py', '--run', $lrun) 's3_gate'
    Step $qc @('scripts\lumen\blind.py', 'build', '--run', $lrun) 'blind.py build (selected, no front)'
    M6 'full-c-check' 'C drive check (final)' @('--tag', 'final')
    Log 'm6_base step 5 done'
} catch {
    $errText = "$_"
    $rc = 1
    Log "STOP: $errText"
    try { & $qc -X utf8 $mb full-c-check --config $cfg --run $Run --tag fail } catch {}
} finally {
    Write-JsonFile "$LogBase.exit.json" ([ordered]@{ status = $(if ($rc -eq 0) { 'success' } else { 'failed' }); exit_code = $rc;
        finished_at = (Get-Date -Format o); error = $errText;
        out_tail = (Get-Tail "$LogBase.out.log" 20); err_tail = (Get-Tail "$LogBase.err.log" 20) })
}
exit $rc
