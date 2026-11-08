# m6_base run002 runner, step 2 (configs\m6_base\run002.yaml; scripts\lumen\m6_base.py). Independent process:
#   prepare -> dry-run repro -> ComfyUI: repro 2 images (D_A038, B_A038) -> repro-check (pixel-identical to run001, else STOP)
#   -> dry-run smoke -> ComfyUI: B' smoke 1 image -> score -> check-smoke -> C check
#   -> dry-run full -> ComfyUI: B' full 24 (smoke image skipped) -> score (B' only; D, B imported from run001) -> C check
#   -> wrinkle (record only; D, B, B' = 72) -> summary -> blind page (72) -> C check. The blind server is started separately.
# Watch (process exit is the signal): logs\m6_base_run002_<time>.launch.json / .exit.json; watch_job.py --launch <launch.json>
# Usage:
#   powershell -ExecutionPolicy Bypass -File C:\Lumen\app\scripts\run_m6_base_run002.ps1 [-Only repro|smoke]
param(
    [string]$Run = '20261108_run002',
    [ValidateSet('all', 'repro', 'smoke')][string]$Only = 'all',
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
    $out = "$logs\m6_base_run002_$(Get-Date -Format yyyyMMdd_HHmmss)"
    $p = Start-Process powershell -ArgumentList @('-ExecutionPolicy', 'Bypass', '-File', $PSCommandPath, '-Run', $Run, '-Only', $Only,
        '-LogBase', $out, '-Inner') -RedirectStandardOutput "$out.out.log" -RedirectStandardError "$out.err.log" -WindowStyle Hidden -PassThru
    Write-JsonFile "$out.launch.json" ([ordered]@{ job = "m6_base_run002_$Only"; pid = $p.Id; started_at = (Get-Date -Format o);
        out_log = "$out.out.log"; err_log = "$out.err.log"; exit_file = "$out.exit.json" })
    Write-Output "started m6_base run002 ($Only), PID $($p.Id); watch: C:\Lumen\envs\qc\Scripts\python.exe -X utf8 scripts\lumen\watch_job.py --launch $out.launch.json"
    exit 0
}

Set-Location C:\Lumen\app
. "$PSScriptRoot\load_env.ps1"
$env:TMP = 'C:\Lumen\tmp'; $env:TEMP = 'C:\Lumen\tmp'
$qc = 'C:\Lumen\envs\qc\Scripts\python.exe'
$comfy = 'C:\Lumen\envs\comfy\Scripts\python.exe'
$wr = 'C:\Lumen\envs\wrinkle\Scripts\python.exe'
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
function Generate($scale) { Step $comfy @('scripts\m1_generate.py', '--config', $cfg, '--run', $Run, '--scale', $scale) "generate $scale" }
function WrinklePreflight {
    $pf = & $qc -X utf8 -c "import yaml; f = yaml.safe_load(open(r'configs\judge\judge.yaml', encoding='utf-8'))['preflight']['wrinkle']; print(f['min_free_vram_mib'], f['min_free_ram_mib'])"
    if ($LASTEXITCODE) { throw 'cannot read judge.yaml preflight.wrinkle' }
    $minV, $minR = [int]($pf -split ' ')[0], [int]($pf -split ' ')[1]
    for ($t = 1; $t -le 5; $t++) {
        $vram = [int]((& nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) | Select-Object -First 1)
        $ram = [int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1024)
        Log "wrinkle preflight $t/5: free VRAM $vram MiB (need >= $minV), RAM $ram MiB (need >= $minR)"
        if ($vram -ge $minV -and $ram -ge $minR) { return }
        if ($t -lt 5) { Start-Sleep 300 }
    }
    throw 'wrinkle preflight: VRAM/RAM insufficient after 5 checks; stop (thresholds unchanged, no programs closed)'
}

$rc = 0; $errText = $null
try {
    if (ComfyAlive) { throw 'ComfyUI is already running (not started by this job)' }
    M6 'prepare' 'prepare'
    Log '=== reproducibility (D_A038, B_A038 vs run001)'
    M6 'dry-run' 'dry-run repro' @('--scale', 'repro') $comfy
    WithComfy 'repro' { Generate 'repro' }
    M6 'repro-check' 'repro-check (pixel-identical to run001)'
    M6 'c-check' 'C drive check (repro)' @('--tag', 'repro')
    if ($Only -eq 'repro') { Log 'repro only: done'; return }
    Log "=== B' smoke (1 image)"
    M6 'dry-run' 'dry-run smoke' @('--scale', 'smoke') $comfy
    WithComfy 'smoke' { Generate 'smoke' }
    M6 'score' 'score (smoke)'
    M6 'check-smoke' 'check-smoke'
    M6 'c-check' 'C drive check (smoke)' @('--tag', 'smoke')
    if ($Only -eq 'smoke') { Log 'smoke only: done'; return }
    Log "=== B' full (24 images)"
    M6 'dry-run' 'dry-run full' @('--scale', 'full') $comfy
    WithComfy 'full' { Generate 'full' }
    M6 'score' "score (B' 24 + D, B imported)"
    M6 'c-check' 'C drive check (generate)' @('--tag', 'generate')
    Log '=== wrinkle (record only)'
    M6 'wrinkle-list' 'wrinkle list'
    $env:LUMEN_WRINKLE_DATA = "$rd\eval\wrinkle_data"
    Step $qc @('scripts\lumen\judge_wrinkle_lmk.py', 'landmarks', '--shas', "$rd\eval\wrinkle_data\shas.txt") 'wrinkle landmarks'
    WrinklePreflight
    Step $wr @('scripts\lumen\judge_wrinkle.py', 'infer', '--shas', "$rd\eval\wrinkle_data\shas.txt") 'wrinkle masks'
    Step $qc @('scripts\lumen\judge_wrinkle_lmk.py', 'features') 'wrinkle features'
    Remove-Item Env:\LUMEN_WRINKLE_DATA
    M6 'summary' 'summary'
    M6 'blind-build' 'blind-build (72)'
    M6 'c-check' 'C drive check (final)' @('--tag', 'final')
    Log 'm6_base run002 step 2 done'
} catch {
    $errText = "$_"
    $rc = 1
    Log "STOP: $errText"
    try { & $qc -X utf8 $mb c-check --config $cfg --run $Run --tag fail } catch {}
} finally {
    Write-JsonFile "$LogBase.exit.json" ([ordered]@{ status = $(if ($rc -eq 0) { 'success' } else { 'failed' }); exit_code = $rc;
        finished_at = (Get-Date -Format o); error = $errText;
        out_tail = (Get-Tail "$LogBase.out.log" 20); err_tail = (Get-Tail "$LogBase.err.log" 20) })
}
exit $rc
