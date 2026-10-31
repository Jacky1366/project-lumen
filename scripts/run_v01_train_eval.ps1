# 訓練 → 評估 串接（Jacky 2026-10-31，v0.1）的獨立程序執行器：
#   1. 開訓前 VRAM／RAM 檢查（training.preflight 的門檻）：不足就等 5 分鐘再查，最多再查 4 次，仍不足就停止（不降低門檻、不關程式）
#   2. s5_train.py prepare → lora\train_config.yaml 的 lr_scheduler 必須是 constant，不是就停止
#   3. run_stage5.ps1 -Scale <Scale>（文字條件比對 check_text_cond 不通過就不訓練 → prepare → train）
#   4. run_eval_chain.ps1（冒煙 <Smoke> → 通過才跑 <Full>）；-SkipEval 時不跑
# -DryRun：只做 1 次 VRAM／RAM 檢查（不等待、不判失敗）、prepare 與 lr_scheduler 檢查，其他步驟只印出指令；-DryRunFail：DryRun 最後以失敗結束（驗證 exit.json）
# 監看：<run>\logs\train_eval_<時間>.launch.json、.exit.json；watch_job.py --launch <launch.json> --once
# 用法：
#   powershell -ExecutionPolicy Bypass -File C:\Lumen\app\scripts\run_v01_train_eval.ps1 -Run 20261026_v01full001 [-SkipEval] [-DryRun]
param([Parameter(Mandatory = $true)][string]$Run, [string]$Character = 'luna', [string]$Scale = 'v01',
      [string]$Smoke = 'pilot_smoke', [string]$Full = 'pilot', [switch]$SkipEval, [switch]$DryRun, [switch]$DryRunFail,
      [switch]$EvalOnly, [ValidateSet('error', 'warn')][string]$SeenCheck = 'error',
      [string]$LogBase, [switch]$Inner)
# -EvalOnly：已訓練完成，只做 VRAM／RAM 檢查 → 評估（訓練與 prepare 不跑）；-SeenCheck 傳給 eval_lora.py --seen-check
$ErrorActionPreference = 'Stop'
Set-Location C:\Lumen\app
$logs = "L:\LumenData\characters\$Character\runs\$Run\logs"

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
    if (-not (Test-Path $logs)) { throw "沒有 $logs" }
    $tag = $(if ($DryRun -or $DryRunFail) { 'train_eval_dryrun' } elseif ($EvalOnly) { 'eval_only' } else { 'train_eval' })
    $out = "$logs\$($tag)_$(Get-Date -Format yyyyMMdd_HHmmss)"
    $argv = @('-ExecutionPolicy', 'Bypass', '-File', $PSCommandPath, '-Run', $Run, '-Character', $Character, '-Scale', $Scale,
              '-Smoke', $Smoke, '-Full', $Full, '-SeenCheck', $SeenCheck, '-LogBase', $out, '-Inner')
    if ($SkipEval) { $argv += '-SkipEval' }
    if ($EvalOnly) { $argv += '-EvalOnly' }
    if ($DryRun) { $argv += '-DryRun' }
    if ($DryRunFail) { $argv += '-DryRun', '-DryRunFail' }
    $p = Start-Process powershell -ArgumentList $argv -RedirectStandardOutput "$out.out.log" -RedirectStandardError "$out.err.log" `
        -WindowStyle Hidden -PassThru
    Write-JsonFile "$out.launch.json" ([ordered]@{ job = $tag; run = $Run; scale = $Scale; skip_eval = [bool]$SkipEval; pid = $p.Id;
        started_at = (Get-Date -Format o); out_log = "$out.out.log"; err_log = "$out.err.log"; exit_file = "$out.exit.json" })
    Write-Output "started $tag (PID $($p.Id)); watch: C:\Lumen\envs\qc\Scripts\python.exe -X utf8 scripts\lumen\watch_job.py --launch $out.launch.json --once"
    exit 0
}

[Console]::OutputEncoding = New-Object Text.UTF8Encoding $false   # 重新導向的 log 用 UTF-8（否則中文變成 ?）
. "$PSScriptRoot\load_env.ps1"
$env:TMP = 'C:\Lumen\tmp'; $env:TEMP = 'C:\Lumen\tmp'
$qc = 'C:\Lumen\envs\qc\Scripts\python.exe'
$train = 'C:\Lumen\envs\train\Scripts\python.exe'
function Log($msg) { Write-Output "[$(Get-Date -Format s)] $msg" }
function Get-Free {
    $vram = [int]((& nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) | Select-Object -First 1)
    $ram = [int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1024)
    return @{ vram = $vram; ram = $ram }
}
function Invoke-Child($script, [string[]]$a, $name) {
    # 子程序（-File），log 寫到 run 的 logs\；等它結束、回傳退出碼
    $p = Start-Process powershell -ArgumentList (@('-ExecutionPolicy', 'Bypass', '-File', $script) + $a) `
        -RedirectStandardOutput "$logs\$name.out.log" -RedirectStandardError "$logs\$name.err.log" -WindowStyle Hidden -Wait -PassThru
    return $p.ExitCode
}

$rc = 0; $errText = $null; $info = [ordered]@{}
try {
    $pf = & $qc -X utf8 -c "import sys; sys.path.insert(0, 'scripts/lumen'); from common import load; _, p = load('$Character'); f = p['training']['preflight']; print(f['min_free_vram_mib'], f['min_free_ram_mib'])"
    if ($LASTEXITCODE) { throw '讀不到 training.preflight' }
    $minV, $minR = [int]($pf -split ' ')[0], [int]($pf -split ' ')[1]
    $tries = $(if ($DryRun) { 1 } else { 5 })   # 第 1 次 ＋ 最多再查 4 次
    $ok = $false
    for ($t = 1; $t -le $tries; $t++) {
        $f = Get-Free
        Log "VRAM／RAM 檢查 $t/$tries：可用 VRAM $($f.vram) MiB（需 ≥ $minV）、RAM $($f.ram) MiB（需 ≥ $minR）"
        if ($f.vram -ge $minV -and $f.ram -ge $minR) { $ok = $true; break }
        if ($t -lt $tries) { Log '不足，5 分鐘後再查'; Start-Sleep 300 }
    }
    $info.preflight = [ordered]@{ ok = $ok; vram = $f.vram; ram = $f.ram; min_vram = $minV; min_ram = $minR; checks = $t }
    if (-not $ok -and -not $DryRun) { throw "VRAM／RAM 不足（查了 $tries 次），停止；不降低門檻、不關閉程式" }

    if ($EvalOnly) {
        $s5 = "L:\LumenData\characters\$Character\runs\$Run\eval\stage5.json"
        if (-not (Test-Path $s5)) { throw "沒有 $s5（尚未訓練）" }
        Log ">> run_eval_chain.ps1 $Smoke → $Full（SeenCheck $SeenCheck）"
        if ($DryRun) { Log 'DRY-RUN：不執行評估' } else {
            $r = Invoke-Child 'C:\Lumen\app\scripts\run_eval_chain.ps1' @('-Run', $Run, '-Smoke', $Smoke, '-Full', $Full, '-Character', $Character, '-SeenCheck', $SeenCheck) "eval_chain_$Full"
            $info.eval_exit = $r
            if ($r) { throw "run_eval_chain.ps1 失敗（$r）；log：$logs\eval_chain_$Full.out.log" }
            Log '評估完成'
        }
        Log 'eval_only done'
    } else {
    Log ">> s5_train.py prepare --scale $Scale"
    & $train -X utf8 scripts\lumen\s5_train.py prepare --character $Character --run $Run --scale $Scale
    if ($LASTEXITCODE) { throw "s5_train.py prepare 失敗（$LASTEXITCODE）" }
    $sched = & $qc -X utf8 -c "import sys, yaml; c = yaml.safe_load(open(sys.argv[1], encoding='utf-8')); t = c['config']['process'][0]['train']; print(t.get('lr_scheduler'), t.get('lr'))" "L:\LumenData\characters\$Character\runs\$Run\lora\train_config.yaml"
    Log "train_config.yaml：lr_scheduler、lr = $sched"
    $info.lr_scheduler = $sched
    if (($sched -split ' ')[0] -ne 'constant') { throw "lr_scheduler 不是 constant（$sched），停止" }

    if ($DryRun) {
        Log "DRY-RUN：run_stage5.ps1 -Run $Run -Scale $Scale -Character $Character（log：stage5_$Scale.out.log）"
        if (-not $SkipEval) { Log "DRY-RUN：run_eval_chain.ps1 -Run $Run -Smoke $Smoke -Full $Full（log：eval_chain_$Full.out.log）" }
        if ($DryRunFail) { throw 'DRY-RUN：依 -DryRunFail 以失敗結束（驗證 exit.json）' }
    } else {
        Log ">> run_stage5.ps1 -Scale $Scale"
        $r = Invoke-Child 'C:\Lumen\app\scripts\run_stage5.ps1' @('-Run', $Run, '-Scale', $Scale, '-Character', $Character) "stage5_$Scale"
        $info.stage5_exit = $r
        if ($r) { throw "run_stage5.ps1 失敗（$r）；log：$logs\stage5_$Scale.out.log" }
        Log '訓練完成'
        if ($SkipEval) {
            Log '依 -SkipEval 不跑評估'
        } else {
            Log ">> run_eval_chain.ps1 $Smoke → $Full"
            $r = Invoke-Child 'C:\Lumen\app\scripts\run_eval_chain.ps1' @('-Run', $Run, '-Smoke', $Smoke, '-Full', $Full, '-Character', $Character, '-SeenCheck', $SeenCheck) "eval_chain_$Full"
            $info.eval_exit = $r
            if ($r) { throw "run_eval_chain.ps1 失敗（$r）；log：$logs\eval_chain_$Full.out.log" }
            Log '評估完成'
        }
    }
    Log 'train_eval done'
    }   # -not EvalOnly
} catch {
    $errText = "$_"; $rc = 1; Log "STOP: $errText"
} finally {
    Write-JsonFile "$LogBase.exit.json" ([ordered]@{ status = $(if ($rc -eq 0) { 'success' } else { 'failed' }); exit_code = $rc;
        finished_at = (Get-Date -Format o); error = $errText; info = $info;
        out_tail = (Get-Tail "$LogBase.out.log" 20); err_tail = (Get-Tail "$LogBase.err.log" 20) })
}
exit $rc
