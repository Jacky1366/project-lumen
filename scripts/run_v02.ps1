# v0.2 runner (configs\v02_dataset\plan.yaml; scripts\lumen\v02.py). Independent process; watch with watch_job.py.
#   -Stage gen_b      : prepare -> ComfyUI: upsample 48 (then restart) -> dry-run smoke -> ComfyUI: B smoke 3 -> score -> check-smoke
#                       -> dry-run full -> ComfyUI: B full 48 (smoke skipped) -> score (prescreen) -> C check -> blind1-build -> expr-sheet
#   -Stage train_eval : (after assemble) C baseline -> VRAM/RAM check (10 min wait, 1 retry) -> run_stage5.ps1 -Scale v02
#                       -> eval-prepare -> ComfyUI: eval smoke 2 -> eval-smoke-check -> ComfyUI: eval full -> eval-score -> C check -> blind2-build
# Logs: B run logs\ (gen_b) or v0.2 luna run logs\ (train_eval): v02_<stage>_<time>.launch.json / .exit.json
# Usage:
#   powershell -ExecutionPolicy Bypass -File C:\Lumen\app\scripts\run_v02.ps1 -Stage gen_b
param(
    [Parameter(Mandatory = $true)][ValidateSet('gen_b', 'train_eval')][string]$Stage,
    [string]$BRun = '20261115_b001',
    [string]$V02Run = '20261115_v02full001',
    [string]$LogBase,   # internal
    [switch]$Inner
)
$ErrorActionPreference = 'Stop'
$brd = "L:\LumenData\experiments\v02\$BRun"
$lrd = "L:\LumenData\characters\luna\runs\$V02Run"
$logs = $(if ($Stage -eq 'gen_b') { "$brd\logs" } else { "$lrd\logs" })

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
    $out = "$logs\v02_$($Stage)_$(Get-Date -Format yyyyMMdd_HHmmss)"
    $p = Start-Process powershell -ArgumentList @('-ExecutionPolicy', 'Bypass', '-File', $PSCommandPath, '-Stage', $Stage, '-BRun', $BRun,
        '-V02Run', $V02Run, '-LogBase', $out, '-Inner') -RedirectStandardOutput "$out.out.log" -RedirectStandardError "$out.err.log" -WindowStyle Hidden -PassThru
    Write-JsonFile "$out.launch.json" ([ordered]@{ job = "v02_$Stage"; pid = $p.Id; started_at = (Get-Date -Format o);
        out_log = "$out.out.log"; err_log = "$out.err.log"; exit_file = "$out.exit.json" })
    Write-Output "started v02 $Stage, PID $($p.Id); watch: C:\Lumen\envs\qc\Scripts\python.exe -X utf8 scripts\lumen\watch_job.py --launch $out.launch.json"
    exit 0
}

[Console]::OutputEncoding = New-Object Text.UTF8Encoding $false
Set-Location C:\Lumen\app
. "$PSScriptRoot\load_env.ps1"
$env:TMP = 'C:\Lumen\tmp'; $env:TEMP = 'C:\Lumen\tmp'
$qc = 'C:\Lumen\envs\qc\Scripts\python.exe'
$comfy = 'C:\Lumen\envs\comfy\Scripts\python.exe'
$cfg = 'configs\v02_dataset\plan.yaml'
$v = 'scripts\lumen\v02.py'
function Log($msg) { Write-Output "[$(Get-Date -Format s)] $msg" }
function ComfyAlive { try { Invoke-RestMethod http://127.0.0.1:8188/system_stats -TimeoutSec 2 | Out-Null; return $true } catch { return $false } }
function Step($py, $argv, $what) {
    Log ">> $what"
    & $py -X utf8 @argv
    if ($LASTEXITCODE) { throw "$what failed (exit $LASTEXITCODE)" }
}
function V2($mode, $what, [string[]]$extra = @(), $py = $qc) { Step $py (@($v, $mode, '--config', $cfg) + $extra) $what }
function WithComfy($tag, [scriptblock]$body) {
    V2 'preflight' "preflight ($tag)" @() $comfy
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
function Generate($scale) { Step $comfy @('scripts\m1_generate.py', '--config', $cfg, '--run', $BRun, '--scale', $scale) "generate $scale" }
function Get-Free {
    $vram = [int]((& nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) | Select-Object -First 1)
    $ram = [int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1024)
    return @{ vram = $vram; ram = $ram }
}

$rc = 0; $errText = $null
try {
    if (ComfyAlive) { throw 'ComfyUI is already running (not started by this job)' }
    if ($Stage -eq 'gen_b') {
        V2 'prepare' 'prepare'
        Log '=== upsample 48'
        WithComfy 'upsample' { Step $comfy @('scripts\m1_upsample.py', '--config', $cfg, '--run', $BRun, '--scale', 'full') 'upsample full' }
        Log '=== B smoke (3)'
        V2 'dry-run' 'dry-run smoke' @('--scale', 'smoke') $comfy
        WithComfy 'smoke' { Generate 'smoke' }
        V2 'score' 'score (smoke)'
        V2 'check-smoke' 'check-smoke'
        V2 'c-check' 'C drive check (smoke)' @('--tag', 'smoke')
        Log '=== B full (48)'
        V2 'dry-run' 'dry-run full' @('--scale', 'full') $comfy
        WithComfy 'full' { Generate 'full' }
        V2 'score' 'score (48, prescreen)'
        V2 'c-check' 'C drive check (generate)' @('--tag', 'generate')
        V2 'blind1-build' 'blind1-build'
        V2 'expr-sheet' 'expr-sheet'
        Log 'v02 gen_b done'
    } else {
        if (-not (Test-Path "$lrd\eval\assemble.json")) { throw "no $lrd\eval\assemble.json (assemble first)" }
        V2 'v02-baseline' 'C baseline (v0.2 run)'
        $pf = & $qc -X utf8 -c "import sys; sys.path.insert(0, 'scripts/lumen'); from common import load; _, p = load('luna'); f = p['training']['preflight']; print(f['min_free_vram_mib'], f['min_free_ram_mib'])"
        if ($LASTEXITCODE) { throw 'cannot read training.preflight' }
        $minV, $minR = [int]($pf -split ' ')[0], [int]($pf -split ' ')[1]
        $ok = $false
        for ($t = 1; $t -le 2; $t++) {
            $f = Get-Free
            Log "train preflight $t/2: free VRAM $($f.vram) MiB (need >= $minV), RAM $($f.ram) MiB (need >= $minR)"
            if ($f.vram -ge $minV -and $f.ram -ge $minR) { $ok = $true; break }
            if ($t -lt 2) { Log 'insufficient; wait 10 min'; Start-Sleep 600 }
        }
        if (-not $ok) { throw 'VRAM/RAM insufficient for training after retry; stop (thresholds unchanged, no programs closed)' }
        if (-not (Test-Path "$lrd\eval\stage5.json")) {
            Log '>> run_stage5.ps1 -Scale v02'
            $p = Start-Process powershell -ArgumentList @('-ExecutionPolicy', 'Bypass', '-File', 'C:\Lumen\app\scripts\run_stage5.ps1', '-Run', $V02Run, '-Scale', 'v02') `
                -RedirectStandardOutput "$logs\stage5_v02.out.log" -RedirectStandardError "$logs\stage5_v02.err.log" -WindowStyle Hidden -Wait -PassThru
            if ($p.ExitCode) { throw "run_stage5.ps1 failed ($($p.ExitCode)); log: $logs\stage5_v02.out.log" }
            Log 'training done'
        } else { Log 'stage5.json exists: training skipped' }
        V2 'eval-prepare' 'eval-prepare'
        WithComfy 'v02eval_smoke' { V2 'eval-generate' 'eval-generate smoke' @('--scale', 'smoke') $comfy }
        V2 'eval-smoke-check' 'eval-smoke-check'
        WithComfy 'v02eval_full' { V2 'eval-generate' 'eval-generate full' @('--scale', 'full') $comfy }
        V2 'eval-score' 'eval-score'
        V2 'c-check' 'C drive check (eval)' @('--tag', 'eval', '--where', 'v02')
        V2 'blind2-build' 'blind2-build (80)'
        Log 'v02 train_eval done'
    }
} catch {
    $errText = "$_"
    $rc = 1
    Log "STOP: $errText"
} finally {
    Write-JsonFile "$LogBase.exit.json" ([ordered]@{ status = $(if ($rc -eq 0) { 'success' } else { 'failed' }); exit_code = $rc;
        finished_at = (Get-Date -Format o); error = $errText;
        out_tail = (Get-Tail "$LogBase.out.log" 20); err_tail = (Get-Tail "$LogBase.err.log" 20) })
}
exit $rc
