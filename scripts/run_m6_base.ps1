# m6_base pilot runner (configs\m6_base\pilot.yaml; scripts\lumen\m6_base.py). Independent process:
#   prepare -> dry-run smoke -> ComfyUI: smoke 3 images (D, B; preflight before) -> score -> check-smoke
#   -> dry-run full -> ComfyUI: full 48 (smoke images skipped) -> score -> C check
#   -> wrinkle: list -> landmarks (qc) -> preflight 3000/8192 -> U-Net masks (wrinkle env) -> features (qc)
#   -> summary -> blind page -> C check. The blind server is started separately.
# Watch (process exit is the signal): logs\m6_base_<time>.launch.json / .exit.json; watch_job.py --launch <launch.json> --once
# Usage:
#   powershell -ExecutionPolicy Bypass -File C:\Lumen\app\scripts\run_m6_base.ps1 [-Only smoke]
param(
    [string]$Run = '20261105_run001',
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
    $out = "$logs\m6_base_$(Get-Date -Format yyyyMMdd_HHmmss)"
    $p = Start-Process powershell -ArgumentList @('-ExecutionPolicy', 'Bypass', '-File', $PSCommandPath, '-Run', $Run, '-Only', $Only,
        '-LogBase', $out, '-Inner') -RedirectStandardOutput "$out.out.log" -RedirectStandardError "$out.err.log" -WindowStyle Hidden -PassThru
    Write-JsonFile "$out.launch.json" ([ordered]@{ job = "m6_base_$Only"; pid = $p.Id; started_at = (Get-Date -Format o);
        out_log = "$out.out.log"; err_log = "$out.err.log"; exit_file = "$out.exit.json" })
    Write-Output "started m6_base ($Only), PID $($p.Id); watch: C:\Lumen\envs\qc\Scripts\python.exe -X utf8 scripts\lumen\watch_job.py --launch $out.launch.json --once"
    exit 0
}

Set-Location C:\Lumen\app
. "$PSScriptRoot\load_env.ps1"
$env:TMP = 'C:\Lumen\tmp'; $env:TEMP = 'C:\Lumen\tmp'
$qc = 'C:\Lumen\envs\qc\Scripts\python.exe'
$comfy = 'C:\Lumen\envs\comfy\Scripts\python.exe'
$wr = 'C:\Lumen\envs\wrinkle\Scripts\python.exe'
$cfg = 'configs\m6_base\pilot.yaml'
$mb = 'scripts\lumen\m6_base.py'
function Log($msg) { Write-Output "[$(Get-Date -Format s)] $msg" }
function ComfyAlive { try { Invoke-RestMethod http://127.0.0.1:8188/system_stats -TimeoutSec 2 | Out-Null; return $true } catch { return $false } }
function Step($py, $argv, $what) {
    Log ">> $what"
    & $py -X utf8 @argv
    if ($LASTEXITCODE) { throw "$what failed (exit $LASTEXITCODE)" }
}
function WithComfy($tag, [scriptblock]$body) {
    Step $comfy @($mb, 'preflight', '--run', $Run) "preflight ($tag)"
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
    Step $qc @($mb, 'prepare', '--run', $Run) 'prepare'
    Log '=== smoke (3 images)'
    Step $comfy @($mb, 'dry-run', '--run', $Run, '--scale', 'smoke') 'dry-run smoke'
    WithComfy 'smoke' { Step $comfy @('scripts\m1_generate.py', '--config', $cfg, '--run', $Run, '--scale', 'smoke') 'generate smoke' }
    Step $qc @($mb, 'score', '--run', $Run) 'score (smoke)'
    Step $qc @($mb, 'check-smoke', '--run', $Run) 'check-smoke'
    Step $qc @($mb, 'c-check', '--run', $Run, '--tag', 'smoke') 'C drive check (smoke)'
    if ($Only -eq 'smoke') { Log 'smoke only: done'; return }
    Log '=== smoke passed -> full (48 images)'
    Step $comfy @($mb, 'dry-run', '--run', $Run, '--scale', 'full') 'dry-run full'
    WithComfy 'full' { Step $comfy @('scripts\m1_generate.py', '--config', $cfg, '--run', $Run, '--scale', 'full') 'generate full' }
    Step $qc @($mb, 'score', '--run', $Run) 'score (48)'
    Step $qc @($mb, 'c-check', '--run', $Run, '--tag', 'generate') 'C drive check (generate)'
    Log '=== wrinkle (record only)'
    Step $qc @($mb, 'wrinkle-list', '--run', $Run) 'wrinkle list'
    $env:LUMEN_WRINKLE_DATA = "$rd\eval\wrinkle_data"
    Step $qc @('scripts\lumen\judge_wrinkle_lmk.py', 'landmarks', '--shas', "$rd\eval\wrinkle_data\shas.txt") 'wrinkle landmarks'
    WrinklePreflight
    Step $wr @('scripts\lumen\judge_wrinkle.py', 'infer', '--shas', "$rd\eval\wrinkle_data\shas.txt") 'wrinkle masks'
    Step $qc @('scripts\lumen\judge_wrinkle_lmk.py', 'features') 'wrinkle features'
    Remove-Item Env:\LUMEN_WRINKLE_DATA
    Step $qc @($mb, 'summary', '--run', $Run) 'summary'
    Step $qc @($mb, 'blind-build', '--run', $Run) 'blind-build'
    Step $qc @($mb, 'c-check', '--run', $Run, '--tag', 'final') 'C drive check (final)'
    Log 'm6_base pilot done'
} catch {
    $errText = "$_"
    $rc = 1
    Log "STOP: $errText"
    try { & $qc -X utf8 $mb c-check --run $Run --tag fail } catch {}
} finally {
    Write-JsonFile "$LogBase.exit.json" ([ordered]@{ status = $(if ($rc -eq 0) { 'success' } else { 'failed' }); exit_code = $rc;
        finished_at = (Get-Date -Format o); error = $errText;
        out_tail = (Get-Tail "$LogBase.out.log" 20); err_tail = (Get-Tail "$LogBase.err.log" 20) })
}
exit $rc
