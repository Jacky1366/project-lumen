# Lumen Judge（docs/judge-plan.md）長任務的獨立程序執行器：
#   -Mode features：judge_dataset.py features（qc 環境；InsightFace CPU ＋ CLIP）
#   -Mode vlm-smoke：judge_vlm.py smoke --image <Image>（train 環境）
#   -Mode vlm：judge_vlm.py features（train 環境）
#   -Mode train：judge_train.py（階段 3；train 環境，只用 CPU）
#   -Mode exam-predict：judge.py predict（qc 環境，CPU）：2×2 期末考 80 張的 P(是)（configs\v01_age2x2\experiment.yaml judge_exam）
# 開跑前 VRAM／RAM 檢查（configs\judge\judge.yaml 的 preflight.<features|vlm>）：不足就等 5 分鐘再查，最多再查 4 次，仍不足就停止
# （不降低門檻、不關閉程式）。監看：L:\LumenData\judge\logs\<mode>_<時間>.launch.json；watch_job.py --launch <launch.json> --once
# 用法：
#   powershell -ExecutionPolicy Bypass -File C:\Lumen\app\scripts\run_judge.ps1 -Mode features
#   -Stage stage3_v2：評審 v2（docs/judge-plan.md 15.3；資料 L:\LumenData\judge\v2\）；適用 table-v2／features／train／exam-predict
#   -Experiment v01_basestr -Model <name>：exam-predict 改用該實驗（第二次考試）；模型名稱由 -Model 指定（預設 experiment 的 judge_exam.model）
#   -Mode dreamsim-fetch／dreamsim-smoke／dreamsim -Stage stage3_v3：judge_dreamsim.py（dreamsim 環境；權重與快取在 L:\LumenData\models\dreamsim\）
#   -Mode wrinkle-fetch／wrinkle-texcheck／wrinkle-outcheck／wrinkle-smoke [-Image <sha256>]／wrinkle-infer -Image <sha 清單檔> -Stage stage3_v3：judge_wrinkle.py（wrinkle 環境）
#   -Mode wrinkle-lmk -Image <sha 清單檔>：judge_wrinkle_lmk.py landmarks（qc 環境，InsightFace CPU）；-Mode wrinkle-feat：judge_wrinkle_lmk.py features（qc 環境，CPU）→ wrinkle.csv
#   -Mode featsel -Stage stage3_v3 -RunName <名稱> -Sets dumb,hand[,hand+<候選>]：judge_featsel.py（train 環境，只用 CPU；configs\judgeeatsel.yaml）
param([Parameter(Mandatory = $true)][ValidateSet('table', 'features', 'vlm-smoke', 'vlm', 'train', 'exam-predict', 'featsel', 'dreamsim-fetch', 'dreamsim-smoke', 'dreamsim', 'wrinkle-fetch', 'wrinkle-texcheck', 'wrinkle-outcheck', 'wrinkle-smoke', 'wrinkle-infer', 'wrinkle-lmk', 'wrinkle-feat')][string]$Mode, [string]$Image,
      [ValidateSet('stage3', 'stage3_v2', 'stage3_v3')][string]$Stage = 'stage3', [string]$Experiment = 'v01_age2x2', [string]$Model,
      [string]$RunName, [string]$Sets,   # RunName：不可用 $Name（load_env.ps1 的迴圈會覆蓋 $name）
      [string]$LogBase, [switch]$Inner)
$ErrorActionPreference = 'Stop'
Set-Location C:\Lumen\app
$logs = 'L:\LumenData\judge\logs'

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
    $out = "$logs\$($Mode)_$(Get-Date -Format yyyyMMdd_HHmmss)"
    $argv = @('-ExecutionPolicy', 'Bypass', '-File', $PSCommandPath, '-Mode', $Mode, '-LogBase', $out, '-Inner',
              '-Stage', $Stage, '-Experiment', $Experiment)
    if ($Image) { $argv += '-Image', $Image }
    if ($Model) { $argv += '-Model', $Model }
    if ($RunName) { $argv += '-RunName', $RunName }
    if ($Sets) { $argv += '-Sets', $Sets }
    $p = Start-Process powershell -ArgumentList $argv -RedirectStandardOutput "$out.out.log" -RedirectStandardError "$out.err.log" `
        -WindowStyle Hidden -PassThru
    Write-JsonFile "$out.launch.json" ([ordered]@{ job = "judge_$Mode"; pid = $p.Id; started_at = (Get-Date -Format o);
        out_log = "$out.out.log"; err_log = "$out.err.log"; exit_file = "$out.exit.json" })
    Write-Output "started judge_$Mode (PID $($p.Id)); watch: C:\Lumen\envs\qc\Scripts\python.exe -X utf8 scripts\lumen\watch_job.py --launch $out.launch.json --once"
    exit 0
}

[Console]::OutputEncoding = New-Object Text.UTF8Encoding $false
. "$PSScriptRoot\load_env.ps1"
$env:TMP = 'C:\Lumen\tmp'; $env:TEMP = 'C:\Lumen\tmp'
$qc = 'C:\Lumen\envs\qc\Scripts\python.exe'
$train = 'C:\Lumen\envs\train\Scripts\python.exe'
$ds = 'C:\Lumen\envs\dreamsim\Scripts\python.exe'
$wr = 'C:\Lumen\envs\wrinkle\Scripts\python.exe'
function Log($msg) { Write-Output "[$(Get-Date -Format s)] $msg" }

$env:LUMEN_JUDGE_STAGE = $Stage
$rc = 0; $errText = $null; $info = [ordered]@{ mode = $Mode; stage = $Stage; experiment = $Experiment }
try {
    $key = $(if ($Mode -eq 'features') { 'features' } elseif ($Mode -in 'train', 'table', 'featsel') { 'train' } elseif ($Mode -eq 'exam-predict') { 'predict' } elseif ($Mode -like 'dreamsim*') { 'dreamsim' } elseif ($Mode -in 'wrinkle-lmk', 'wrinkle-feat') { 'predict' } elseif ($Mode -like 'wrinkle*') { 'wrinkle' } else { 'vlm' })
    $pf = & $qc -X utf8 -c "import yaml; f = yaml.safe_load(open(r'configs\judge\judge.yaml', encoding='utf-8'))['preflight']['$key']; print(f['min_free_vram_mib'], f['min_free_ram_mib'])"
    if ($LASTEXITCODE) { throw '讀不到 judge.yaml 的 preflight' }
    $minV, $minR = [int]($pf -split ' ')[0], [int]($pf -split ' ')[1]
    $ok = $false
    for ($t = 1; $t -le 5; $t++) {
        $vram = [int]((& nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) | Select-Object -First 1)
        $ram = [int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1024)
        Log "VRAM／RAM 檢查 $t/5：可用 VRAM $vram MiB（需 ≥ $minV）、RAM $ram MiB（需 ≥ $minR）"
        if ($vram -ge $minV -and $ram -ge $minR) { $ok = $true; break }
        if ($t -lt 5) { Log '不足，5 分鐘後再查'; Start-Sleep 300 }
    }
    $info.preflight = [ordered]@{ ok = $ok; vram = $vram; ram = $ram; min_vram = $minV; min_ram = $minR; checks = $t }
    if (-not $ok) { throw "VRAM／RAM 不足（查了 5 次），停止；不降低門檻、不關閉程式" }
    if ($Mode -eq 'features') {
        & $qc -X utf8 scripts\lumen\judge_dataset.py features
    } elseif ($Mode -eq 'table') {
        & $qc -X utf8 scripts\lumen\judge_dataset.py table
    } elseif ($Mode -eq 'exam-predict') {
        # 評估組：experiment.yaml 的 conditions（＋ anchor）用到的 set（依出現順序、不重複）
        $ex = & $qc -X utf8 -c "import yaml; e = yaml.safe_load(open(r'configs\$Experiment\experiment.yaml', encoding='utf-8')); j = e['judge_exam']; print(e['run']); print(j['out']); print(j.get('model') or j['model_preferred']); print(' '.join(dict.fromkeys(c['set'] for c in list(e['conditions'].values()) + list((e.get('anchor') or {}).values()) if isinstance(c, dict))))"
        if ($LASTEXITCODE) { throw "讀不到 $Experiment\experiment.yaml 的 judge_exam" }
        $ev = "L:\LumenData\characters\luna\runs\$($ex[0])\eval"
        $name = $(if ($Model) { $Model } else { $ex[2] })
        $sums = @($ex[3] -split ' ' | ForEach-Object { "$ev\$_\summary.json" })
        $info.model = $name; $info.summaries = $sums
        & $qc -X utf8 scripts\lumen\judge.py predict --stage $Stage --name $name --summary @sums --out $ex[1]
    } elseif ($Mode -like 'dreamsim*') {
        $sub = @{ 'dreamsim-fetch' = 'fetch'; 'dreamsim-smoke' = 'smoke'; 'dreamsim' = 'features' }[$Mode]
        & $ds -X utf8 scripts\lumen\judge_dreamsim.py $sub
    } elseif ($Mode -eq 'wrinkle-lmk') {
        & $qc -X utf8 scripts\lumen\judge_wrinkle_lmk.py landmarks --shas $Image
    } elseif ($Mode -eq 'wrinkle-feat') {
        & $qc -X utf8 scripts\lumen\judge_wrinkle_lmk.py features
    } elseif ($Mode -like 'wrinkle*') {
        $sub = $Mode.Substring(8)
        $wa = @($sub)
        if ($sub -eq 'smoke' -and $Image) { $wa += '--sha', $Image }
        if ($sub -eq 'infer') { if (-not $Image) { throw 'wrinkle-infer 需要 -Image <sha 清單檔>' }; $wa += '--shas', $Image }
        $info.wrinkle_args = $wa
        & $wr -X utf8 scripts\lumen\judge_wrinkle.py @wa
    } elseif ($Mode -eq 'featsel') {
        if (-not $RunName -or -not $Sets) { throw 'featsel 需要 -RunName 與 -Sets' }
        $info.run_name = $RunName; $info.sets = $Sets
        & $train -X utf8 scripts\lumen\judge_featsel.py --name $RunName --sets @($Sets -split ',')
    } elseif ($Mode -eq 'train') {
        & $train -X utf8 scripts\lumen\judge_train.py
    } elseif ($Mode -eq 'vlm-smoke') {
        & $train -X utf8 scripts\lumen\judge_vlm.py smoke --image $Image
    } else {
        & $train -X utf8 scripts\lumen\judge_vlm.py features
    }
    if ($LASTEXITCODE) { throw "$Mode 失敗（$LASTEXITCODE）" }
    Log "$Mode done"
} catch {
    $errText = "$_"; $rc = 1; Log "STOP: $errText"
} finally {
    Write-JsonFile "$LogBase.exit.json" ([ordered]@{ status = $(if ($rc -eq 0) { 'success' } else { 'failed' }); exit_code = $rc;
        finished_at = (Get-Date -Format o); error = $errText; info = $info;
        out_tail = (Get-Tail "$LogBase.out.log" 20); err_tail = (Get-Tail "$LogBase.err.log" 20) })
}
exit $rc
